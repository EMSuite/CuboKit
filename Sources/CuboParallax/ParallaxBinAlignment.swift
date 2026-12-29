//
//  ParallaxBinAlignment.swift
//  One alignment bin of py4DSTEM's `Parallax.reconstruct`, for a stack held in Double or in Float32. `ParallaxReconstruction`
//  checks the input, chooses the bins and hands the state from one bin to the next.
//
//  Every image is shifted by itself and every sum over the images takes them in input order, so the images are spread over the
//  cores and the results have the same bits on any number of them.
//

import CuboCore
import Foundation

/// The images of a stack, one after the other, in the storage of the result they end up in.
protocol ParallaxImageStack: Sendable {
    associatedtype Element: BinaryFloatingPoint & Sendable
    /// `count` copies of `image`.
    init(repeating image: [Element], count: Int)
    var count: Int { get }
    func withImage<R>(_ index: Int, _ body: (UnsafeBufferPointer<Element>) throws -> R) rethrows -> R
    mutating func setImage(_ index: Int, to image: [Element])
    /// An image that varies by less than this share of its mean (root mean square) is constant up to the rounding of the Fourier shifts.
    static var flatContrast: Double { get }
    /// The periodic Fourier translation in this storage's precision.
    static func shifted(_ image: [Element], by shift: ParallaxShift, with shifter: ParallaxFourierShifter) throws -> [Element]
}

/// Double images, one array each: ``ParallaxReconstructionResult``.
struct ParallaxDoubleStack: ParallaxImageStack {
    var images: [[Double]]
    init(_ images: [[Double]]) { self.images = images }
    init(repeating image: [Double], count: Int) { images = [[Double]](repeating: image, count: count) }
    var count: Int { images.count }
    func withImage<R>(_ index: Int, _ body: (UnsafeBufferPointer<Double>) throws -> R) rethrows -> R {
        try images[index].withUnsafeBufferPointer(body)
    }
    mutating func setImage(_ index: Int, to image: [Double]) { images[index] = image }
    static let flatContrast = 1e-12
    static func shifted(_ image: [Double], by shift: ParallaxShift, with shifter: ParallaxFourierShifter) throws -> [Double] {
        try shifter.shifted(image, by: shift)
    }
}

/// Float32 images in one array: ``ParallaxStreamedReconstructionResult``.
struct ParallaxSingleStack: ParallaxImageStack {
    var values: [Float]
    let count: Int, pixels: Int
    init(_ values: [Float], count: Int) { self.values = values; self.count = count; pixels = values.count / count }
    init(repeating image: [Float], count: Int) {
        self.count = count; pixels = image.count
        values = [Float](unsafeUninitializedCapacity: count * image.count) { buffer, filled in
            for i in 0..<count { _ = buffer[(i * image.count)...].initialize(from: image) }
            filled = count * image.count
        }
    }
    func withImage<R>(_ index: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        try values.withUnsafeBufferPointer { try body(UnsafeBufferPointer(rebasing: $0[index * pixels ..< (index + 1) * pixels])) }
    }
    mutating func setImage(_ index: Int, to image: [Float]) {
        values.replaceSubrange(index * pixels ..< (index + 1) * pixels, with: image)
    }
    static let flatContrast = 1e-5
    static func shifted(_ image: [Float], by shift: ParallaxShift, with shifter: ParallaxFourierShifter) throws -> [Float] {
        try shifter.shiftedSingle(image, by: shift)
    }
}

private struct ParallaxGroupKey: Hashable { let row: Int; let column: Int }

/// The alignment between two bins: what py4DSTEM keeps on the object (`_stack_BF_shifted`, `_stack_mask`, `_xy_shifts`,
/// `_recon_BF`, `_recon_mask`, `error_iterations`) and what does not change from one bin to the next.
struct ParallaxBinAlignment<Stack: ParallaxImageStack> {
    let rows: Int, columns: Int
    let detectorIndices: [[Int]]
    let basis: [[Double]]
    let options: ParallaxReconstructionOptions
    /// Mean of the preprocessed stack and the edge window's sum over all images. Both stay those of the preprocessing.
    let stackMean: Double, maskSum: Double
    let shifter: ParallaxFourierShifter

    var stack: Stack, masks: Stack
    var shifts: [ParallaxShift]
    var image: [Stack.Element], mask: [Stack.Element]
    var errors: [Double], bins: [Double]

    private var count: Int { rows * columns }

    /// The groups of images aligned together at `bin`, from the centre outward, equal radii in lexicographic order.
    func groups(bin: Double) -> [[Int]] {
        let medianRow = Self.median(detectorIndices.map { Double($0[0]) }), medianColumn = Self.median(detectorIndices.map { Double($0[1]) })
        let binShift = options.centeredAlignmentBins ? 0.0 : 0.5
        var members: [ParallaxGroupKey: [Int]] = [:]
        for (i, index) in detectorIndices.enumerated() {
            let key = ParallaxGroupKey(row: Int(((Double(index[0]) - medianRow) / bin + binShift).rounded(.toNearestOrEven)),
                          column: Int(((Double(index[1]) - medianColumn) / bin + binShift).rounded(.toNearestOrEven)))
            members[key, default: []].append(i)
        }
        return members.keys.sorted {
            let a = $0.row * $0.row + $0.column * $0.column, b = $1.row * $1.row + $1.column * $1.column
            if a != b { return a < b }
            return ($0.row, $0.column) < ($1.row, $1.column)
        }.map { members[$0]! }
    }

    /// Runs one bin. `step` receives `(completed, total)` over the groups that are correlated and then the images that are shifted.
    /// The state is only good for a further bin when this returns: after an error it is to be thrown away.
    mutating func align(bin: Double, isCancelled: (() -> Bool)?, step: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws {
        try parallaxCheckCancelled(isCancelled)
        let n = stack.count, groups = groups(bin: bin), steps = groups.count + n
        var update = [ParallaxShift](repeating: ParallaxShift(row: 0, column: 0), count: n)
        var reference = try shifter.spectrum(of: image.map { Double($0) })
        for (index, group) in groups.enumerated() {
            try parallaxCheckCancelled(isCancelled)
            var moving = try shifter.spectrum(of: mean(of: group))
            let shift = try correlationShift(reference: reference, moving: moving)
            for i in group { update[i] = shift }
            if options.runningAverage {
                moving = try shifter.shifting(moving, by: shift)
                let weight = Double(index + 1), previous = Double(index)
                for p in 0..<count {
                    reference.real[p] = reference.real[p] * previous / weight + moving.real[p] / weight
                    reference.imaginary[p] = reference.imaginary[p] * previous / weight + moving.imaginary[p] / weight
                }
            }
            step?(index + 1, steps)
        }

        // Constrain the update to the shift basis.
        let fittedRows = Self.project(shifts.indices.map { shifts[$0].row + update[$0].row }, onto: basis)
        let fittedColumns = Self.project(shifts.indices.map { shifts[$0].column + update[$0].column }, onto: basis)
        for i in 0..<n {
            update[i] = ParallaxShift(row: fittedRows[i] - shifts[i].row, column: fittedColumns[i] - shifts[i].column)
            shifts[i] = ParallaxShift(row: shifts[i].row + update[i].row, column: shifts[i].column + update[i].column)
        }
        guard update.allSatisfy({ $0.row.isFinite && $0.column.isFinite }) else { throw ParallaxError.nonfiniteValues }

        // Centre the shifts by an integer roll.
        guard let rowRoll = checkedInt(Self.median(shifts.map(\.row)).rounded(.toNearestOrEven)),
              let columnRoll = checkedInt(Self.median(shifts.map(\.column)).rounded(.toNearestOrEven)) else {
            throw ParallaxError.nonfiniteValues
        }
        shifts = shifts.map { ParallaxShift(row: $0.row - Double(rowRoll), column: $0.column - Double(columnRoll)) }
        try shiftImages(by: update, rowRoll: rowRoll, columnRoll: columnRoll, isCancelled: isCancelled) { step?(groups.count + $0, steps) }

        (image, mask) = Self.estimate(stack: stack, masks: masks, count: count, stackMean: stackMean)
        var error = 0.0
        for i in 0..<n {
            stack.withImage(i) { values in masks.withImage(i) { weights in
                for p in 0..<count { error += abs(Double(values[p]) - Double(image[p])) * Double(weights[p]) }
            } }
        }
        error = error / maskSum / stackMean
        guard error.isFinite, image.allSatisfy(\.isFinite) else { throw ParallaxError.nonfiniteValues }
        errors.append(error)
        bins.append(bin)
    }

    private func correlationShift(reference: ParallaxSpectrum, moving: ParallaxSpectrum) throws -> ParallaxShift {
        do {
            // A constant leaves rounding noise in the correlation, whose peak would pass for a shift.
            guard !Self.isFlat(reference), !Self.isFlat(moving) else { throw ParallaxAlignmentError.degenerateCorrelation }
            return try shifter.correlationShift(reference: reference, moving: moving, upsampleFactor: options.crossCorrelationUpsampleFactor)
        } catch ParallaxAlignmentError.degenerateCorrelation where options.flatCorrelation == .zeroShift {
            return ParallaxShift(row: 0, column: 0)
        }
    }

    /// Whether the image of this spectrum is constant: the power beside its mean's is the variance (Parseval).
    private static func isFlat(_ spectrum: ParallaxSpectrum) -> Bool {
        var varying = 0.0
        for p in 1..<spectrum.real.count { varying += spectrum.real[p] * spectrum.real[p] + spectrum.imaginary[p] * spectrum.imaginary[p] }
        return varying.squareRoot() <= Stack.flatContrast * abs(spectrum.real[0])
    }

    /// The mean image of a group, added up in input order.
    private func mean(of group: [Int]) -> [Double] {
        Self.strips(count) { strip, sum in
            for i in group { stack.withImage(i) { values in for p in strip { sum[p] += Double(values[p]) } } }
            for p in strip { sum[p] /= Double(group.count) }
        }
    }

    /// Fourier-shifts every image and its mask, then rolls both back by the whole pixels the shifts were centred by.
    private mutating func shiftImages(by update: [ParallaxShift], rowRoll: Int, columnRoll: Int, isCancelled: (() -> Bool)?,
                                      completed: (Int) -> Void) throws {
        let rows = rows, columns = columns, shifter = shifter, n = stack.count
        let cores = max(ProcessInfo.processInfo.activeProcessorCount, 1)
        // Two finished images for each slot wait for the end of a batch: at most 256 MB of them, or one slot's. Images so large that
        // fewer slots than cores fit leave cores idle.
        let slots = min(2 * cores, max((256 << 20) / (2 * count * MemoryLayout<Stack.Element>.stride), 1), n)
        var first = 0
        while first < n {
            try parallaxCheckCancelled(isCancelled)
            let batch = first..<min(first + slots, n)
            var results = [Result<(image: [Stack.Element], mask: [Stack.Element]), any Error>?](repeating: nil, count: batch.count)
            results.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let out = buffer.baseAddress!        // each slot is written by its own iteration
                let stack = stack, masks = masks                          // let go before the first image is replaced
                DispatchQueue.concurrentPerform(iterations: batch.count) { slot in
                    let i = batch.lowerBound + slot
                    (out + slot).pointee = Result {
                        func moved(_ source: Stack) throws -> [Stack.Element] {
                            let shifted = try Stack.shifted(source.withImage(i) { Array($0) }, by: update[i], with: shifter)
                            return rowRoll == 0 && columnRoll == 0 ? shifted
                                : Self.roll(shifted, rows: rows, columns: columns, rowOffset: rowRoll, columnOffset: columnRoll)
                        }
                        return (try moved(stack), try moved(masks))
                    }
                }
            }
            for (slot, result) in results.enumerated() {
                try parallaxCheckCancelled(isCancelled)
                let moved = try result!.get()
                stack.setImage(first + slot, to: moved.image)
                masks.setImage(first + slot, to: moved.mask)
                completed(first + slot + 1)
            }
            first = batch.upperBound
        }
    }

    // MARK: - pieces

    /// `(stackMean * (1 - clip(mask)) + mean(stack * masks)) / (mask + 1 - clip(mask))`, with `mask = mean(masks)`.
    static func estimate(stack: Stack, masks: Stack, count: Int, stackMean: Double) -> (image: [Stack.Element], mask: [Stack.Element]) {
        let n = Double(stack.count)
        var mask = strips(count) { strip, sum in
            for i in 0..<masks.count { masks.withImage(i) { weights in for p in strip { sum[p] += Double(weights[p]) } } }
        }
        var image = strips(count) { strip, sum in
            for i in 0..<stack.count {
                stack.withImage(i) { values in masks.withImage(i) { weights in
                    for p in strip { sum[p] += Double(values[p]) * Double(weights[p]) }
                } }
            }
        }
        for p in 0..<count {
            mask[p] /= n
            let inverse = 1 - min(max(mask[p], 0), 1)
            image[p] = (stackMean * inverse + image[p] / n) / (mask[p] + inverse)
        }
        return (image.map { Stack.Element($0) }, mask.map { Stack.Element($0) })
    }

    /// An image of zeros filled in on every core, each core its own strip of the pixels.
    private static func strips(_ count: Int, _ body: @Sendable (_ strip: Range<Int>, _ image: UnsafeMutablePointer<Double>) -> Void) -> [Double] {
        var out = [Double](repeating: 0, count: count)
        let parts = min(max(ProcessInfo.processInfo.activeProcessorCount, 1), max(count / 1024, 1))
        out.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let image = buffer.baseAddress!
            DispatchQueue.concurrentPerform(iterations: parts) { part in
                body(count * part / parts ..< count * (part + 1) / parts, image)
            }
        }
        return out
    }

    /// Least-squares fit `basis * lstsq(basis, y)`: the orthogonal projection of `y` onto the column space.
    /// Columns whose residual after Gram-Schmidt is below `rows * eps(Float)` of the largest column norm are dropped,
    /// like NumPy's `rcond=None` cut for rank-deficient bases (the projection does not depend on the null space).
    private static func project(_ y: [Double], onto basis: [[Double]]) -> [Double] {
        let scale = basis.map { sqrt($0.reduce(0) { $0 + $1 * $1 }) }.max() ?? 0
        let cut = Double(y.count) * Double(Float.ulpOfOne) * scale
        var orthonormal: [[Double]] = []
        for column in basis {
            var w = column
            for _ in 0..<2 {
                for q in orthonormal {
                    let dot = zip(w, q).reduce(0) { $0 + $1.0 * $1.1 }
                    for p in w.indices { w[p] -= dot * q[p] }
                }
            }
            let norm = sqrt(w.reduce(0) { $0 + $1 * $1 })
            if norm > cut { orthonormal.append(w.map { $0 / norm }) }
        }
        var fit = [Double](repeating: 0, count: y.count)
        for q in orthonormal {
            let dot = zip(y, q).reduce(0) { $0 + $1.0 * $1.1 }
            for p in fit.indices { fit[p] += dot * q[p] }
        }
        return fit
    }

    private static func median(_ values: [Double]) -> Double { NumPyMedian.median(of: values) ?? .nan }

    /// `np.roll(image, (-rowOffset, -columnOffset), axis=(0, 1))`.
    private static func roll(_ image: [Stack.Element], rows: Int, columns: Int, rowOffset: Int, columnOffset: Int) -> [Stack.Element] {
        let rowOffset = rowOffset % rows, columnOffset = columnOffset % columns        // a continued result may bring any shift
        var out = image
        for r in 0..<rows {
            let sourceRow = ((r + rowOffset) % rows + rows) % rows
            for c in 0..<columns {
                out[r * columns + c] = image[sourceRow * columns + ((c + columnOffset) % columns + columns) % columns]
            }
        }
        return out
    }
}
