import Foundation
import CuboCore
import Synchronization

/// Result of a kernel-density upsampling of an aligned bright-field stack.
public struct ParallaxSubpixelResult: Sendable {
    /// Upsampled image, row-major, `rows * columns` values.
    public let image: [Double]
    /// Rows of the upsampled image.
    public let rows: Int
    /// Columns of the upsampled image.
    public let columns: Int
    /// The upsampling factor used.
    public let factor: Double
}

/// Upsampling factor limits and the default choice of py4DSTEM `subpixel_alignment`.
public struct ParallaxUpsampleLimits: Sendable, Equatable {
    /// Scan sampling over the bright-field Nyquist sampling.
    public let brightField: Double
    /// Clamped to at least one, as in the reference.
    public let darkField: Double
    /// The requested factor, or the reference heuristic's choice.
    public let factor: Double
}

/// Per-scan-position probe corrections in input scan pixels, row-major `rows * columns`.
public struct ParallaxProbeOffsets: Sendable, Equatable {
    public let rows: [Double]
    public let columns: [Double]
    public init(rows: [Double], columns: [Double]) { self.rows = rows; self.columns = columns }
}

/// Which implementation of the position-correction loop runs.
public enum ParallaxPositionCorrectionVariant: Sendable {
    /// py4DSTEM `subpixel_alignment`: Double arithmetic, optional Gaussian and Butterworth regularisation of the
    /// offsets, the step floor applied to every site, and a site whose gradient is zero (0/0) left where it is, as
    /// py4DSTEM's NaN score comparison leaves it.
    case py4DSTEM
    /// The source application's loop: Float arithmetic for the offsets, steps and scores (the deposition itself is
    /// Double, rounded to Float for scoring), no regularisation (`gaussianSigma`, `lowpass` and `highpass` must be
    /// `nil`), the step floor applied only to sites whose move was rejected, and a zero or non-finite gradient
    /// norm giving a zero move.
    case application
}

/// Options for iterative probe-position correction (py4DSTEM `position_correction_*`).
public struct ParallaxPositionCorrectionOptions: Sendable {
    /// The loop to run; py4DSTEM's unless asked otherwise.
    public var variant = ParallaxPositionCorrectionVariant.py4DSTEM
    public var iterations: Int
    public var initialStep = 1.0
    public var minimumStep = 0.1
    public var stepFactor = 0.75
    public var checkerboard = false
    /// Gaussian regularisation sigmas in angstroms for the row and column offsets.
    public var gaussianSigma: ParallaxShift? = nil
    /// Butterworth cutoffs in 1/angstrom for the row and column offsets.
    public var lowpass: ParallaxShift? = nil
    public var highpass: ParallaxShift? = nil
    public var butterworthOrder = (2, 2)
    public init(iterations: Int) { self.iterations = iterations }
}

/// Probe offsets and the mean-score history (`iterations + 1` entries).
public struct ParallaxPositionCorrectionResult: Sendable {
    public let offsets: ParallaxProbeOffsets
    public let scores: [Double]
    /// Final upsampled image computed with the corrected positions.
    public let image: ParallaxSubpixelResult
}

/// Kernel-density subpixel upsampling (py4DSTEM `subpixel_alignment`, bilinear or Lanczos deposition).
public enum ParallaxSubpixel: Sendable {
    /// Coordinates on the upsampled grid at or beyond this are refused as `ParallaxError.invalidInput`: they come from a slip in
    /// a shift, offset or step, and `Int(_:)` would trap on the largest of them.
    static let gridLimit = 1e12
    /// The largest Lanczos order (taps per side); py4DSTEM's use is 3 to 5.
    static let maximumLanczosOrder = 1024

    /// The reference's factor heuristic. `maxReciprocalVector` is the largest bright-field reciprocal
    /// vector length (1/angstrom), `reciprocalSampling` the detector sampling (1/angstrom per pixel).
    public static func upsampleLimits(scanSampling: Double, maxReciprocalVector: Double,
        reciprocalSampling: Double, detectorRows: Int, requested: Double? = nil) throws -> ParallaxUpsampleLimits {
        guard scanSampling.isFinite, scanSampling > 0, maxReciprocalVector.isFinite, maxReciprocalVector > 0,
            reciprocalSampling.isFinite, reciprocalSampling > 0, detectorRows > 0 else { throw ParallaxError.invalidInput }
        let bf = scanSampling / (1 / maxReciprocalVector / 2)
        let df = max(scanSampling / (1 / (reciprocalSampling * Double(detectorRows))), 1)
        let factor = requested ?? (bf * 1.5 > df ? df : bf * 1.5 > 1 ? bf * 1.5 : max(df * 2 / 3, 1))
        guard factor.isFinite, factor >= 1 else { throw ParallaxError.invalidInput }
        return .init(brightField: bf, darkField: df, factor: factor)
    }

    /// Deposits every image pixel at `(index + shift) * factor` (bilinear, or Lanczos of the given order with the
    /// reference's own second-axis window `sinc((i - dy)/order)`), wraps periodically, blurs with a Gaussian of
    /// `sigmaPixels * factor` (reflect boundaries, 4-sigma truncation) and divides by the blurred density
    /// (1 where the density is at most 1e-3). Optionally divides the spectrum by the pixel-sinc.
    ///
    /// An upsampled image that needs more than `memoryLimit` bytes (32 a point; half the physical memory by default) throws
    /// `MemoryCapExceeded`; `lowpass` needs up to 24 a point on top. A Lanczos order above 1024 and a
    /// shift or offset that is not finite or lands beyond 1e12 upsampled pixels throw `ParallaxError.invalidInput`.
    public static func kernelDensity(images: [[Double]], rows: Int, columns: Int, shifts: [ParallaxShift],
        factor: Double, sigmaPixels: Double = 0.125, lanczosOrder: Int? = nil, lowpass: Bool = false,
        probeOffsets: ParallaxProbeOffsets? = nil,
        memoryLimit: Int = MemoryCapExceeded.defaultCap()) throws -> ParallaxSubpixelResult {
        guard !images.isEmpty, images.count == shifts.count, factor.isFinite, factor >= 1, sigmaPixels.isFinite,
            sigmaPixels >= 0, probeOffsets == nil || (fills(probeOffsets!.rows.count, rows: rows, columns: columns) && probeOffsets!.columns.count == probeOffsets!.rows.count),
            lanczosOrder == nil || (1...maximumLanczosOrder).contains(lanczosOrder!),
            shifts.allSatisfy({ $0.row.isFinite && $0.column.isFinite }) else { throw ParallaxError.invalidInput }
        for image in images { try validateParallaxImage(image, rows: rows, columns: columns) }
        guard let outRows = checkedInt((Double(rows) * factor).rounded(.toNearestOrEven)),
            let outColumns = checkedInt((Double(columns) * factor).rounded(.toNearestOrEven)),
            outRows > 0, outColumns > 0, checkedProduct(outRows, outColumns) != nil else { throw ParallaxError.invalidInput }
        let total = try checkedMapCount("The upsampled parallax image", rows: outRows, columns: outColumns,
            elementBytes: 4 * MemoryLayout<Double>.stride, cap: memoryLimit)
        func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(.pi * x) / (.pi * x) }
        var (count, output) = try deposit(images, rows: rows, columns: columns, shifts: shifts, factor: factor, lanczosOrder: lanczosOrder,
                                          probeOffsets: probeOffsets, outRows: outRows, outColumns: outColumns)
        let sigma = sigmaPixels * factor
        count = try gaussian(count, outRows, outColumns, sigma); output = try gaussian(output, outRows, outColumns, sigma)
        for i in 0..<total { output[i] = count[i] > 1e-3 ? output[i] / count[i] : 1 }
        if lowpass {
            let fft = FFT2D(rows: outRows, columns: outColumns)
            var im = [Double](repeating: 0, count: total)
            fft.transform(&output, &im, inverse: false)
            for r in 0..<outRows { for c in 0..<outColumns {
                let d = sinc(parallaxFrequency(r, outRows)) * sinc(parallaxFrequency(c, outColumns)), i = r * outColumns + c
                output[i] /= d; im[i] /= d
            } }
            fft.transform(&output, &im, inverse: true)
        }
        guard output.allSatisfy(\.isFinite) else { throw ParallaxError.nonfiniteValues }
        return .init(image: output, rows: outRows, columns: outColumns, factor: factor)
    }

    /// Spreads every pixel over the cells around its place on the upsampled grid: the sums of the weights and of the weighted values.
    /// Each core takes a band of the upsampled rows and goes through the images in order, past the rows of pixels that land elsewhere.
    private static func deposit(_ images: [[Double]], rows: Int, columns: Int, shifts: [ParallaxShift], factor: Double, lanczosOrder: Int?,
                                probeOffsets: ParallaxProbeOffsets?, outRows: Int, outColumns: Int) throws -> (weights: [Double], values: [Double]) {
        // How far the offsets of a row of pixels reach. A coordinate grows with its offset, so the ends stand for all between.
        var lowest = [Double](repeating: 0, count: rows), highest = lowest
        if let probeOffsets {
            guard probeOffsets.rows.allSatisfy(\.isFinite), probeOffsets.columns.allSatisfy(\.isFinite) else { throw ParallaxError.invalidInput }
            for r in 0..<rows {
                let row = probeOffsets.rows[(r * columns)..<((r + 1) * columns)]
                lowest[r] = row.min()!; highest[r] = row.max()!
            }
        }
        @Sendable func place(_ pixel: Int, _ offset: Double, _ shift: Double) -> Double { (Double(pixel) + offset + shift) * factor }
        let columnOffsets = (0..<columns).map { (c: Int) -> (low: Double, high: Double) in
            guard let probeOffsets else { return (0, 0) }
            var low = Double.infinity, high = -Double.infinity
            for r in 0..<rows { low = min(low, probeOffsets.columns[r * columns + c]); high = max(high, probeOffsets.columns[r * columns + c]) }
            return (low, high)
        }
        for shift in shifts {
            for r in 0..<rows {
                guard abs(place(r, lowest[r], shift.row)) < gridLimit, abs(place(r, highest[r], shift.row)) < gridLimit else { throw ParallaxError.invalidInput }
            }
            for c in 0..<columns {
                guard abs(place(c, columnOffsets[c].low, shift.column)) < gridLimit,
                      abs(place(c, columnOffsets[c].high, shift.column)) < gridLimit else { throw ParallaxError.invalidInput }
            }
        }

        let first = lanczosOrder.map { 1 - $0 } ?? 0, last = lanczosOrder ?? 1, taps = last - first + 1
        let lowestOffset = lowest, highestOffset = highest
        var weights = [Double](repeating: 0, count: outRows * outColumns), values = weights
        weights.withUnsafeMutableBufferPointer { weightBuffer in values.withUnsafeMutableBufferPointer { valueBuffer in
            nonisolated(unsafe) let weights = weightBuffer.baseAddress!, values = valueBuffer.baseAddress!      // a band has its own rows
            ParallaxCores.strips(outRows) { band in
                var rowTap = [Double](repeating: 0, count: taps), columnTap = rowTap, mixedTap = rowTap
                for (image, shift) in zip(images, shifts) {
                    for r in 0..<rows {
                        let low = Int(floor(place(r, lowestOffset[r], shift.row))) + first, high = Int(floor(place(r, highestOffset[r], shift.row))) + last
                        guard reaches(low, high, band, of: outRows) else { continue }
                        for c in 0..<columns {
                            let o = r * columns + c
                            let xr = place(r, probeOffsets?.rows[o] ?? 0, shift.row), xc = place(c, probeOffsets?.columns[o] ?? 0, shift.column)
                            let fr = Int(floor(xr)), fc = Int(floor(xc)), dr = xr - Double(fr), dc = xc - Double(fc)
                            guard reaches(fr + first, fr + last, band, of: outRows) else { continue }
                            let v = image[o]
                            func add(_ i: Int, _ j: Int, _ w: Double) {
                                let row = wrapped(fr + i, outRows)
                                guard band.contains(row) else { return }
                                let t = row * outColumns + wrapped(fc + j, outColumns)
                                weights[t] += w; values[t] += w * v
                            }
                            if let lanczosOrder {
                                for k in 0..<taps {
                                    let i = Double(first + k)
                                    rowTap[k] = sinc(i - dr) * sinc((i - dr) / Double(lanczosOrder))
                                    columnTap[k] = sinc(i - dc); mixedTap[k] = sinc((i - dc) / Double(lanczosOrder))
                                }
                                // the second factor of the column takes the row's index, as py4DSTEM's does
                                for i in 0..<taps { for j in 0..<taps { add(first + i, first + j, rowTap[i] * (columnTap[j] * mixedTap[i])) } }
                            } else {
                                add(0, 0, (1 - dr) * (1 - dc)); add(1, 0, dr * (1 - dc)); add(0, 1, (1 - dr) * dc); add(1, 1, dr * dc)
                            }
                        }
                    }
                }
            }
        } }
        return (weights, values)
    }

    private static func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(.pi * x) / (.pi * x) }

    /// `value` modulo `count`, not negative.
    @inline(__always)
    private static func wrapped(_ value: Int, _ count: Int) -> Int {
        if value >= 0, value < count { return value }
        let r = value % count
        return r >= 0 ? r : r + count
    }

    /// Whether one of the rows `low...high`, each modulo `count`, is in `band`.
    @inline(__always)
    private static func reaches(_ low: Int, _ high: Int, _ band: Range<Int>, of count: Int) -> Bool {
        let start = wrapped(low, count), end = start + high - low       // `end` may be past the last row: it goes on from the first
        return (start < band.upperBound && end >= band.lowerBound) || end - count >= band.lowerBound
    }

    /// `scipy.ndimage.gaussian_filter` (mode reflect, truncate 4) on a row-major image. A kernel of more than 2^20 pixels per
    /// side is refused.
    static func gaussian(_ source: [Double], _ rows: Int, _ columns: Int, _ sigma: Double) throws -> [Double] {
        guard sigma > 0 else { return source }
        guard sigma <= Double(1 << 18) else { throw ParallaxError.invalidInput }
        let radius = Int(4 * sigma + 0.5)
        guard radius > 0 else { return source }
        var weights = (-radius...radius).map { exp(-Double($0 * $0) / (2 * sigma * sigma)) }
        let sum = weights.reduce(0, +); weights = weights.map { $0 / sum }
        let taps = weights
        @Sendable func reflect(_ v: Int, _ n: Int) -> Int {
            guard n > 1 else { return 0 }
            var i = v
            while i < 0 || i >= n { i = i < 0 ? -i - 1 : 2 * n - i - 1 }
            return i
        }
        var along = [Double](repeating: 0, count: rows * columns), out = along
        source.withUnsafeBufferPointer { source in along.withUnsafeMutableBufferPointer { along in
            nonisolated(unsafe) let source = source.baseAddress!, along = along.baseAddress!                    // a strip has its own rows
            ParallaxCores.strips(rows) { strip in
                for r in strip {
                    let line = source + r * columns
                    for c in 0..<columns {
                        var s = 0.0
                        if c >= radius, c + radius < columns {
                            for o in 0...2 * radius { s += line[c - radius + o] * taps[o] }
                        } else {
                            for o in 0...2 * radius { s += line[reflect(c - radius + o, columns)] * taps[o] }
                        }
                        along[r * columns + c] = s
                    }
                }
            }
        } }
        along.withUnsafeBufferPointer { along in out.withUnsafeMutableBufferPointer { out in
            nonisolated(unsafe) let along = along.baseAddress!, out = out.baseAddress!
            ParallaxCores.strips(rows) { strip in
                for r in strip { for o in 0...2 * radius {
                    let line = along + reflect(r - radius + o, rows) * columns, tap = taps[o]
                    for c in 0..<columns { out[r * columns + c] += line[c] * tap }
                } }
            }
        } }
        return out
    }

    /// Mean absolute difference between the bilinearly sampled image and the stack, times `window`: in Double, or in Float for the
    /// application's loop.
    static func scores<T: BinaryFloatingPoint & Sendable>(_ image: [T], imageRows: Int, imageColumns: Int, factor: T, images: [[T]], rows: Int, columns: Int,
        shifts: [(row: T, column: T)], dr: [T], dc: [T], window: [T]?) throws -> [T] {
        var out = [T](repeating: 0, count: rows * columns)
        let refused = Atomic<Bool>(false), limit = T(gridLimit)
        out.withUnsafeMutableBufferPointer { out in image.withUnsafeBufferPointer { image in
            nonisolated(unsafe) let out = out.baseAddress!, image = image.baseAddress!                          // a strip has its own rows
            ParallaxCores.strips(rows) { strip in
                for (b, measured) in images.enumerated() {
                    let shift = shifts[b]
                    for r in strip { for c in 0..<columns {
                        let o = r * columns + c
                        let xr = (T(r) + dr[o] + shift.row) * factor, xc = (T(c) + dc[o] + shift.column) * factor
                        guard abs(xr) < limit, abs(xc) < limit else { refused.store(true, ordering: .relaxed); return }   // NaN too
                        let fr = Int(xr.rounded(.down)), fc = Int(xc.rounded(.down)), a = xr - T(fr), q = xc - T(fc)
                        let r0 = wrapped(fr, imageRows) * imageColumns, r1 = wrapped(fr + 1, imageRows) * imageColumns
                        let c0 = wrapped(fc, imageColumns), c1 = wrapped(fc + 1, imageColumns)
                        let upper: T = image[r0 + c0] * (1 - a) * (1 - q), lower: T = image[r1 + c0] * a * (1 - q)
                        let upperNext: T = image[r0 + c1] * (1 - a) * q, lowerNext: T = image[r1 + c1] * a * q
                        out[o] += abs(upper + lower + upperNext + lowerNext - measured[o])
                    } }
                }
                for o in strip.lowerBound * columns ..< strip.upperBound * columns { out[o] = out[o] / T(images.count) * (window?[o] ?? 1) }
            }
        } }
        guard !refused.load(ordering: .relaxed) else { throw ParallaxError.invalidInput }
        return out
    }

    private static func scores(_ image: ParallaxSubpixelResult, images: [[Double]], rows: Int, columns: Int,
        shifts: [ParallaxShift], dr: [Double], dc: [Double], window: [Double]?) throws -> [Double] {
        try scores(image.image, imageRows: image.rows, imageColumns: image.columns, factor: image.factor, images: images, rows: rows, columns: columns,
                   shifts: shifts.map { ($0.row, $0.column) }, dr: dr, dc: dc, window: window)
    }

    /// Iterative probe-position correction, following py4DSTEM `subpixel_alignment` with
    /// `position_correction_num_iter`. Trial scores always use bilinear sampling; deposition uses
    /// `lanczosOrder` if given. `window` is the padded edge window (`ParallaxPreprocessingResult.paddedWindow`).
    /// `options.variant` selects py4DSTEM's loop (the default) or the source application's.
    /// `isCancelled` is polled before every deposition and iteration and throws `CancellationError` when it returns
    /// true; `progress` receives `(completed, total)` after each iteration. `memoryLimit` is that of
    /// `kernelDensity`, for each upsampled image; from the second on the one before is still held,
    /// 8 bytes a point on top (12 with `options.variant == .application`).
    public static func correctPositions(images: [[Double]], rows: Int, columns: Int, shifts: [ParallaxShift],
        window: [Double], scanSampling: ParallaxShift, factor: Double, sigmaPixels: Double = 0.125,
        lanczosOrder: Int? = nil, lowpass: Bool = false, options: ParallaxPositionCorrectionOptions,
        memoryLimit: Int = MemoryCapExceeded.defaultCap(),
        isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxPositionCorrectionResult {
        guard fills(window.count, rows: rows, columns: columns), images.count == shifts.count,
            images.allSatisfy({ $0.count == window.count }), options.iterations >= 0, options.initialStep > 0, options.minimumStep > 0,
            options.stepFactor > 0, options.stepFactor <= 1, scanSampling.row > 0, scanSampling.column > 0,
            options.butterworthOrder.0 >= 1, options.butterworthOrder.1 >= 1 else { throw ParallaxError.invalidInput }
        let n = window.count
        if options.variant == .application {
            return try correctPositionsApplication(images: images, rows: rows, columns: columns, shifts: shifts,
                window: window, factor: factor, sigmaPixels: sigmaPixels, lanczosOrder: lanczosOrder, lowpass: lowpass,
                options: options, memoryLimit: memoryLimit, isCancelled: isCancelled, progress: progress)
        }
        var dr = [Double](repeating: 0, count: n), dc = dr
        var step = [Double](repeating: options.initialStep, count: n)
        func kde() throws -> ParallaxSubpixelResult {
            try kernelDensity(images: images, rows: rows, columns: columns, shifts: shifts, factor: factor,
                sigmaPixels: sigmaPixels, lanczosOrder: lanczosOrder, lowpass: lowpass,
                probeOffsets: ParallaxProbeOffsets(rows: dr, columns: dc), memoryLimit: memoryLimit)
        }
        try parallaxCheckCancelled(isCancelled)
        var image = try kde()
        var scores = try Self.scores(image, images: images, rows: rows, columns: columns, shifts: shifts, dr: dr, dc: dc, window: window)
        var history = [scores.reduce(0, +) / Double(n)]
        let dirs: [(Double, Double)] = options.checkerboard ? [(-1, 0), (1, 0), (0, -1), (0, 1)] : [(-0.5, 0), (0.5, 0), (0, -0.5), (0, 0.5)]
        for iteration in 0..<options.iterations {
            try parallaxCheckCancelled(isCancelled)
            let trials: [[Double]] = try dirs.map { d in
                try Self.scores(image, images: images, rows: rows, columns: columns, shifts: shifts,
                    dr: (0..<n).map { dr[$0] + d.0 * step[$0] }, dc: (0..<n).map { dc[$0] + d.1 * step[$0] }, window: nil)
            }
            var update = [Bool](repeating: false, count: n)
            if options.checkerboard {
                for i in 0..<n {
                    var best = 0, bestScore = trials[0][i] * window[i]
                    for k in 1..<4 { let v = trials[k][i] * window[i]; if v < bestScore { best = k; bestScore = v } }
                    if bestScore < scores[i] {
                        update[i] = true
                        dr[i] += dirs[best].0 * step[i] * window[i]; dc[i] += dirs[best].1 * step[i] * window[i]
                    }
                }
            } else {
                var ddr = [Double](repeating: 0, count: n), ddc = ddr
                for i in 0..<n {
                    let gr = trials[0][i] - trials[1][i], gc = trials[2][i] - trials[3][i]
                    let d = hypot(gr, gc) / step[i]
                    ddr[i] = gr * window[i] / d; ddc[i] = gc * window[i] / d
                }
                // A zero gradient divides 0 by 0. In py4DSTEM the NaN move gives that site a NaN score, `NaN < score` is false,
                // so the site keeps its offset and its step shrinks while every other site moves on (CuboKit#92). Here the
                // NaN never reaches the trial coordinates (they would trap): the site is scored unmoved and not updated.
                let finite = (0..<n).map { ddr[$0].isFinite && ddc[$0].isFinite }
                let fixed = try Self.scores(image, images: images, rows: rows, columns: columns, shifts: shifts,
                    dr: (0..<n).map { dr[$0] + (finite[$0] ? ddr[$0] : 0) }, dc: (0..<n).map { dc[$0] + (finite[$0] ? ddc[$0] : 0) },
                    window: window)
                for i in 0..<n where finite[i] && fixed[i] < scores[i] { update[i] = true; dr[i] += ddr[i]; dc[i] += ddc[i] }
            }
            for i in 0..<n { if !update[i] { step[i] *= options.stepFactor }; step[i] = max(step[i], options.minimumStep) }
            if let g = options.gaussianSigma {
                dr = try gaussian(dr, rows, columns, g.row / scanSampling.row)
                dc = try gaussian(dc, rows, columns, g.column / scanSampling.column)
            }
            if options.lowpass != nil || options.highpass != nil {
                let fft = FFT2D(rows: rows, columns: columns)
                func filter(_ a: [Double], _ low: Double?, _ high: Double?, _ order: Int) -> [Double] {
                    let mean = a.reduce(0, +) / Double(n)
                    var re = a.map { $0 - mean }, im = [Double](repeating: 0, count: n)
                    fft.transform(&re, &im, inverse: false)
                    for r in 0..<rows { for c in 0..<columns {
                        let q = hypot(parallaxFrequency(r, rows) / scanSampling.row, parallaxFrequency(c, columns) / scanSampling.column)
                        var env = 1.0
                        if let h = high, h != 0 { env *= 1 - 1 / (1 + pow(q / h, Double(2 * order))) }
                        if let l = low, l != 0 { env *= 1 / (1 + pow(q / l, Double(2 * order))) }
                        re[r * columns + c] *= env; im[r * columns + c] *= env
                    } }
                    fft.transform(&re, &im, inverse: true)
                    return re.map { $0 + mean }
                }
                dr = filter(dr, options.lowpass?.row, options.highpass?.row, options.butterworthOrder.0)
                dc = filter(dc, options.lowpass?.column, options.highpass?.column, options.butterworthOrder.1)
            }
            try parallaxCheckCancelled(isCancelled)
            image = try kde()
            scores = try Self.scores(image, images: images, rows: rows, columns: columns, shifts: shifts, dr: dr, dc: dc, window: window)
            history.append(scores.reduce(0, +) / Double(n))
            progress?(iteration + 1, options.iterations)
        }
        guard dr.allSatisfy(\.isFinite), dc.allSatisfy(\.isFinite) else { throw ParallaxError.nonfiniteValues }
        return .init(offsets: ParallaxProbeOffsets(rows: dr, columns: dc), scores: history, image: image)
    }
}
