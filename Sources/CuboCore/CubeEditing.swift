//
//  CubeEditing.swift
//  Eager edits of a cube that py4DSTEM's `DataCube` methods do: set_scan_shape, swap_RQ, swap_Rxy, swap_Qxy, bin_R, thin_R,
//  pad_Q, resample_Q (bilinear) and median_filter_masked_pixels. `crop_*` and `bin_Q` are ``ViewedCube``.
//
//  Reference: py4DSTEM `preprocess/preprocess.py` at f050d207. Each function reads its source tile by tile (set_scan_shape keeps a
//  loaded cube in its stored type and shares a MemoryCube's memory; the two scan swaps hold the result and one tile) and returns a
//  ``MemoryCube`` with the ``Calibration`` the py4DSTEM function leaves behind (pixel sizes updated; see ``Calibration``).
//  Where py4DSTEM prints a message and returns the cube unchanged (an impossible `set_scan_shape`), the kit throws.
//  Float32 in and out; sums run in Double and are rounded once (NumPy accumulates in Float32: relative 1e-6 of the largest
//  value, the tolerance of ``ViewedCube``'s bin).
//

import Foundation

/// A cube made by an edit, and the calibration that goes with it.
public struct EditedCube: Sendable {
    public let cube: MemoryCube
    public let calibration: Calibration
}

/// py4DSTEM's reshaping and pre-processing of a `DataCube`, on any ``CubeSource``.
///
/// Every edit that reads the cube takes `isCancelled`, polled before each tile (true throws `CancellationError`, as a cancelled
/// task does), and `progress`, the fraction of scan rows done after each tile;
/// ``setScanShape(of:rows:columns:calibration:memoryLimit:)`` has nothing to report beyond the loading. A result larger than
/// `memoryLimit` bytes, by default the machine's memory, throws ``MemoryCapExceeded``; the tile being read comes on top.
public enum CubeEditing {

    // MARK: shape

    /// `set_scan_shape(rows, columns)`: the same patterns in the same order under a new scan shape. Throws
    /// `CuboError.invalidShape` unless `rows * columns` equals the scan count. A ``MemoryCube`` is shared, not copied, so
    /// `memoryLimit` is asked only when another source is loaded.
    public static func setScanShape(of source: some CubeSource, rows: Int, columns: Int,
                                    calibration: Calibration = Calibration(),
                                    memoryLimit: Int = CubeEditing.defaultMemoryLimit) async throws -> EditedCube {
        let s = source.shape
        guard rows > 0, columns > 0, fills(s.scanCount, rows: rows, columns: columns) else { throw CuboError.invalidShape([rows, columns]) }
        let shape = try CubeShape(scanRows: rows, scanColumns: columns, detectorRows: s.detectorRows, detectorColumns: s.detectorColumns)
        // The same elements under a new shape: a MemoryCube is shared as it is, any other source is loaded once (in its stored
        // type when it hands one out).
        let loaded: MemoryCube
        if let memory = source as? MemoryCube { loaded = memory } else { loaded = try await MemoryCube(loading: source, memoryLimit: memoryLimit) }
        return EditedCube(cube: try MemoryCube(reshaping: loaded, to: shape), calibration: calibration)
    }

    /// `swap_RQ`: the first two axes and the last two trade places, so a `(R, R, Q, Q)` cube becomes `(Q, Q, R, R)`.
    public static func swapScanAndDetector(of source: some CubeSource,
                                           calibration: Calibration = Calibration(),
                                           memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                           isCancelled: (@Sendable () -> Bool)? = nil,
                                           progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let out = try CubeShape(scanRows: s.detectorRows, scanColumns: s.detectorColumns, detectorRows: s.scanRows, detectorColumns: s.scanColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let dc = s.detectorCount
        // Read tile by tile into the output: the result and one tile in memory, not a second copy of the cube.
        let o = try await withInterruption(isCancelled) {
            var o = [Float](repeating: 0, count: s.elementCount)
            for range in try ScanTiling.automatic.ranges(for: s) {
                try checkInterrupted()
                let first = range.lowerBound * s.scanColumns
                try await withScanRows(of: source, rows: range) { v in
                    for k in 0..<(range.count * s.scanColumns) { for q in 0..<dc {
                        o[q * s.scanCount + (first + k)] = v[k * dc + q]
                    } }
                }
                progress?(Double(range.upperBound) / Double(s.scanRows))
            }
            return o
        }
        return EditedCube(cube: try MemoryCube(shape: out, values: o), calibration: calibration)
    }

    /// `swap_Rxy`: scan rows and scan columns trade places.
    public static func swapScanAxes(of source: some CubeSource,
                                    calibration: Calibration = Calibration(),
                                    memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                    isCancelled: (@Sendable () -> Bool)? = nil,
                                    progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let out = try CubeShape(scanRows: s.scanColumns, scanColumns: s.scanRows, detectorRows: s.detectorRows, detectorColumns: s.detectorColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let dc = s.detectorCount
        let o = try await withInterruption(isCancelled) {
            var o = [Float](repeating: 0, count: s.elementCount)
            for range in try ScanTiling.automatic.ranges(for: s) {
                try checkInterrupted()
                try await withScanRows(of: source, rows: range) { v in
                    o.withUnsafeMutableBufferPointer { target in
                        for r in range { for c in 0..<s.scanColumns {
                            let from = ((r - range.lowerBound) * s.scanColumns + c) * dc, to = (c * s.scanRows + r) * dc
                            (target.baseAddress! + to).update(from: v + from, count: dc)
                        } }
                    }
                }
                progress?(Double(range.upperBound) / Double(s.scanRows))
            }
            return o
        }
        return EditedCube(cube: try MemoryCube(shape: out, values: o), calibration: calibration)
    }

    /// `swap_Qxy`: detector rows and detector columns trade places in every pattern.
    public static func swapDetectorAxes(of source: some CubeSource,
                                        calibration: Calibration = Calibration(),
                                        memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                        isCancelled: (@Sendable () -> Bool)? = nil,
                                        progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let out = try CubeShape(scanRows: s.scanRows, scanColumns: s.scanColumns, detectorRows: s.detectorColumns, detectorColumns: s.detectorRows)
        try requireMemory(for: out, limit: memoryLimit)
        return try await perPattern(source, outShape: out, calibration: calibration, isCancelled, progress) { p in
            var o = [Float](repeating: 0, count: p.count)
            for r in 0..<s.detectorRows { for c in 0..<s.detectorColumns { o[c * s.detectorRows + r] = p[r * s.detectorColumns + c] } }
            return o
        }
    }

    // MARK: scan

    /// `bin_R(N)`: sums of `N x N` blocks of scan positions after trimming the scan to a multiple of `N` off the END of each
    /// axis; the R pixel size multiplies by `N`. `N = 1` returns the cube. Throws when `N` leaves no scan position.
    public static func binScan(of source: some CubeSource, by factor: Int,
                               calibration: Calibration = Calibration(),
                               memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                               isCancelled: (@Sendable () -> Bool)? = nil,
                               progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        guard factor >= 1 else { throw CuboError.invalidView("the bin factor \(factor) is below 1") }
        let outRows = s.scanRows / factor, outColumns = s.scanColumns / factor
        guard outRows > 0, outColumns > 0 else { throw CuboError.invalidView("binning a \(s.scanRows) x \(s.scanColumns) scan by \(factor) leaves nothing") }
        let out = try CubeShape(scanRows: outRows, scanColumns: outColumns, detectorRows: s.detectorRows, detectorColumns: s.detectorColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let dc = s.detectorCount
        // Sums of Double in block order, rounded once; several output rows per read, the output positions on every core.
        let chunkRows = max(1, min(outRows, (32 << 20) / max(1, factor * s.elementsPerScanRow * MemoryLayout<Float>.stride)))
        let o = try await withInterruption(isCancelled) {
            var o = [Float](repeating: 0, count: out.elementCount)
            var r = 0
            while r < outRows {
                try checkInterrupted()
                let count = min(chunkRows, outRows - r)
                let start = r
                try await withScanRows(of: source, rows: (start * factor)..<((start + count) * factor)) { input in
                    o.withUnsafeMutableBufferPointer { target in
                        binScanRows(input, scanColumns: s.scanColumns, detectorCount: dc, factor: factor, outRowCount: count,
                                    outColumns: outColumns, into: target.baseAddress! + start * outColumns * dc)
                    }
                }
                r += count
                progress?(Double(r) / Double(outRows))
            }
            return o
        }
        return EditedCube(cube: try MemoryCube(shape: out, values: o), calibration: try calibration.afterBinningScan(by: factor))
    }

    /// `thin_R(N)`: every `N`-th scan position in both axes, `floor(R / N)` of them; the R pixel size multiplies by `N`.
    public static func thinScan(of source: some CubeSource, by factor: Int,
                                calibration: Calibration = Calibration(),
                                memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                isCancelled: (@Sendable () -> Bool)? = nil,
                                progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        guard factor >= 1 else { throw CuboError.invalidView("the thinning factor \(factor) is below 1") }
        let outRows = s.scanRows / factor, outColumns = s.scanColumns / factor
        guard outRows > 0, outColumns > 0 else { throw CuboError.invalidView("thinning a \(s.scanRows) x \(s.scanColumns) scan by \(factor) leaves nothing") }
        let out = try CubeShape(scanRows: outRows, scanColumns: outColumns, detectorRows: s.detectorRows, detectorColumns: s.detectorColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let dc = s.detectorCount
        let o = try await withInterruption(isCancelled) {
            var o = [Float](); o.reserveCapacity(out.elementCount)
            for r in 0..<outRows {
                try checkInterrupted()
                let tile = try await source.readScanTile(rows: (r * factor)..<(r * factor + 1)).values
                for c in 0..<outColumns { o.append(contentsOf: tile[(c * factor * dc)..<((c * factor + 1) * dc)]) }
                progress?(Double(r + 1) / Double(outRows))
            }
            return o
        }
        return EditedCube(cube: try MemoryCube(shape: out, values: o), calibration: try calibration.afterThinningScan(by: factor))
    }

    // MARK: detector

    /// How ``padDetector(of:_:calibration:memoryLimit:isCancelled:progress:)`` is told its size.
    public enum PadSpecification: Sendable, Equatable {
        /// py4DSTEM `pad_factor`: each side gets `round(extent * (factor - 1) / 2)` pixels (NumPy rounds half to even). A factor
        /// below 1 throws.
        case factor(rows: Double, columns: Double)
        /// py4DSTEM `output_size`: the extra pixels split with the odd pixel at the END. Smaller than the detector throws.
        case outputSize(rows: Int, columns: Int)
    }

    /// `pad_Q`: zero padding of the detector; the pixel sizes are unchanged (and so is the origin, in pixels, which now sits
    /// further from the first pixel: the caller that stores the origin shifts it by the leading pad, see
    /// ``padLeading(rows:columns:specification:)``).
    public static func padDetector(of source: some CubeSource, _ spec: PadSpecification,
                                   calibration: Calibration = Calibration(),
                                   memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                   isCancelled: (@Sendable () -> Bool)? = nil,
                                   progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let (lr, tr, lc, tc) = try padWidths(rows: s.detectorRows, columns: s.detectorColumns, spec)
        let outRows = s.detectorRows + lr + tr, outColumns = s.detectorColumns + lc + tc
        let out = try CubeShape(scanRows: s.scanRows, scanColumns: s.scanColumns, detectorRows: outRows, detectorColumns: outColumns)
        try requireMemory(for: out, limit: memoryLimit)
        return try await perPattern(source, outShape: out, calibration: calibration, isCancelled, progress) { p in
            var o = [Float](repeating: 0, count: outRows * outColumns)
            for r in 0..<s.detectorRows {
                let from = r * s.detectorColumns, to = (r + lr) * outColumns + lc
                o.replaceSubrange(to..<(to + s.detectorColumns), with: p[from..<(from + s.detectorColumns)])
            }
            return o
        }
    }

    /// The pixels `pad_Q` adds before the first row and the first column.
    public static func padLeading(rows: Int, columns: Int, specification: PadSpecification) throws -> (rows: Int, columns: Int) {
        let w = try padWidths(rows: rows, columns: columns, specification)
        return (w.0, w.2)
    }

    private static func padWidths(rows: Int, columns: Int, _ spec: PadSpecification) throws -> (Int, Int, Int, Int) {
        switch spec {
        case .factor(let fr, let fc):
            guard fr.isFinite, fc.isFinite, fr >= 1, fc >= 1 else { throw CuboError.invalidView("the pad factor must be at least 1") }
            guard let pr = checkedInt((Double(rows) * (fr - 1) / 2).rounded(.toNearestOrEven)),
                  let pc = checkedInt((Double(columns) * (fc - 1) / 2).rounded(.toNearestOrEven)),
                  pr <= maximumExtent, pc <= maximumExtent else {
                throw CuboError.invalidView("padding a \(rows) x \(columns) detector by \(fr) x \(fc) gives more than \(maximumExtent) pixels along an axis")
            }
            return (pr, pr, pc, pc)
        case .outputSize(let r, let c):
            guard r >= rows, c >= columns else { throw CuboError.invalidView("the padded size \(r) x \(c) is smaller than the \(rows) x \(columns) detector") }
            guard r <= maximumExtent, c <= maximumExtent else {
                throw CuboError.invalidView("the padded size \(r) x \(c) has more than \(maximumExtent) pixels along an axis")
            }
            let dr = r - rows, dc = c - columns
            return (dr / 2, dr / 2 + dr % 2, dc / 2, dc / 2 + dc % 2)
        }
    }

    /// How ``resampleDetector(of:_:conserveSums:calibration:memoryLimit:isCancelled:progress:)`` is told its size.
    public enum ResampleSpecification: Sendable, Equatable {
        /// py4DSTEM `resampling_factor`; the output is `round(extent * factor)` (half to even).
        case factor(rows: Double, columns: Double)
        case outputSize(rows: Int, columns: Int)
    }

    /// `resample_Q(method="bilinear")`: scipy's `ndimage.zoom(order=1, mode="nearest", grid_mode=True)` of every pattern, so
    /// output pixel `o` samples the input at `(o + 0.5) * in / out - 0.5`, clamped to the detector, linearly. With
    /// `conserveSums` the result is divided by the product of the two factors as py4DSTEM does. The Q pixel size divides by the
    /// row factor.
    public static func resampleDetector(of source: some CubeSource, _ spec: ResampleSpecification, conserveSums: Bool = false,
                                        calibration: Calibration = Calibration(),
                                        memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                        isCancelled: (@Sendable () -> Bool)? = nil,
                                        progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let outRows: Int, outColumns: Int, fr: Double, fc: Double
        switch spec {
        case .factor(let a, let b):
            guard a.isFinite, b.isFinite, a > 0, b > 0 else { throw CuboError.invalidView("the resampling factor must be positive") }
            guard let r = checkedInt((Double(s.detectorRows) * a).rounded(.toNearestOrEven)),
                  let c = checkedInt((Double(s.detectorColumns) * b).rounded(.toNearestOrEven)) else {
                throw CuboError.invalidView("resampling a \(s.detectorRows) x \(s.detectorColumns) detector by \(a) x \(b) does not give a size")
            }
            outRows = r; outColumns = c
            fr = a; fc = b
        case .outputSize(let r, let c):
            outRows = r; outColumns = c
            fr = Double(r) / Double(s.detectorRows); fc = Double(c) / Double(s.detectorColumns)
        }
        guard outRows > 0, outColumns > 0 else { throw CuboError.invalidView("resampling leaves no detector pixel") }
        guard outRows <= maximumExtent, outColumns <= maximumExtent else {
            throw CuboError.invalidView("the resampled size \(outRows) x \(outColumns) has more than \(maximumExtent) pixels along an axis")
        }
        let out = try CubeShape(scanRows: s.scanRows, scanColumns: s.scanColumns, detectorRows: outRows, detectorColumns: outColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let rowPlan = interpolation(inCount: s.detectorRows, outCount: outRows)
        let columnPlan = interpolation(inCount: s.detectorColumns, outCount: outColumns)
        let divisor = conserveSums ? fr * fc : 1
        let edited = try await perPattern(source, outShape: out, calibration: try calibration.afterResamplingDetector(rowFactor: fr),
                                          isCancelled, progress) { p in
            var o = [Float](repeating: 0, count: outRows * outColumns)
            for r in 0..<outRows {
                let (r0, r1, wr) = rowPlan[r]
                for c in 0..<outColumns {
                    let (c0, c1, wc) = columnPlan[c]
                    let top = Double(p[r0 * s.detectorColumns + c0]) * (1 - wc) + Double(p[r0 * s.detectorColumns + c1]) * wc
                    let bottom = Double(p[r1 * s.detectorColumns + c0]) * (1 - wc) + Double(p[r1 * s.detectorColumns + c1]) * wc
                    // scipy stores the Float32 result; py4DSTEM then divides in Float64
                    o[r * outColumns + c] = Float(Float(top * (1 - wr) + bottom * wr).asDouble / divisor)
                }
            }
            return o
        }
        return edited
    }

    private static func interpolation(inCount: Int, outCount: Int) -> [(Int, Int, Double)] {
        let zoom = Double(inCount) / Double(outCount)
        return (0..<outCount).map { o in
            let x = min(max((Double(o) + 0.5) * zoom - 0.5, 0), Double(inCount - 1))
            let i0 = Int(x.rounded(.down)), i1 = min(i0 + 1, inCount - 1)
            return (i0, i1, x - Double(i0))
        }
    }

    /// `median_filter_masked_pixels(mask, kernel_width)`: every masked detector pixel (row-major order) is replaced, in every
    /// pattern, by the median of the window `[i - floor(k/2), i + ceil(k/2))` for odd `k` or `[i - k/2, i + k/2)` for even `k`,
    /// clipped to the detector and INCLUDING the pixel itself and the replacements made before it, as upstream. An even count
    /// takes the mean of the two middle values in Float32.
    public static func medianFilterMaskedPixels(of source: some CubeSource, mask: [Bool], kernelWidth: Int = 3,
                                                calibration: Calibration = Calibration(),
                                                memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                                isCancelled: (@Sendable () -> Bool)? = nil,
                                                progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        guard mask.count == s.detectorCount else { throw CuboError.valueCountMismatch(expected: s.detectorCount, received: mask.count) }
        try requireMemory(for: s, limit: memoryLimit)
        guard kernelWidth >= 1 else { throw CuboError.invalidView("the median kernel width \(kernelWidth) is below 1") }
        // A window of width k reaches at most k/2 + 1 pixels past a pixel, so once k >= 2 * max(extent) + 1 every window is the
        // whole detector and a wider kernel gives the same result; clamping keeps `kernelWidth + 1` from overflowing.
        let kernelWidth = min(kernelWidth, 2 * max(s.detectorRows, s.detectorColumns) + 1)
        let widthMax = kernelWidth % 2 == 0 ? kernelWidth / 2 : (kernelWidth + 1) / 2
        let widthMin = kernelWidth / 2
        var windows = [(Int, Int, Int, Int, Int, Int)]()   // pixel row, column, then the clipped window
        for r in 0..<s.detectorRows { for c in 0..<s.detectorColumns where mask[r * s.detectorColumns + c] {
            windows.append((r, c, max(0, r - widthMin), min(s.detectorRows, r + widthMax), max(0, c - widthMin), min(s.detectorColumns, c + widthMax)))
        } }
        let medianWindows = windows.map { MedianWindow(row: $0.0, column: $0.1, rowStart: $0.2, rowEnd: $0.3, columnStart: $0.4, columnEnd: $0.5) }
        let all = try await withInterruption(isCancelled) {
            var all = [Float](repeating: 0, count: s.elementCount)
            for range in try ScanTiling.automatic.ranges(for: s) {
                try checkInterrupted()
                let first = range.lowerBound * s.elementsPerScanRow
                try await withScanRows(of: source, rows: range) { input in
                    all.withUnsafeMutableBufferPointer { target in
                        medianFilterPatterns(input, positionCount: range.count * s.scanColumns, detectorRows: s.detectorRows,
                                             detectorColumns: s.detectorColumns, windows: medianWindows, into: target.baseAddress! + first)
                    }
                }
                progress?(Double(range.upperBound) / Double(s.scanRows))
            }
            return all
        }
        return EditedCube(cube: try MemoryCube(shape: s, values: all), calibration: calibration)
    }

    // MARK: plumbing

    /// The longest detector side an edit makes, the limit of the Fourier resampling. A larger ask is a slip in the size, and
    /// memory for it would be asked for before anything else could refuse it.
    static let maximumExtent = FourierResamplePlan.maximumSide

    /// The default of every edit's `memoryLimit`: the machine's memory. An app on an iPad gets less than that and passes its own.
    public static var defaultMemoryLimit: Int { Int(clamping: ProcessInfo.processInfo.physicalMemory) }

    /// Throws ``MemoryCapExceeded`` for a result larger than `limit` bytes, before any of it is allocated.
    static func requireMemory(for shape: CubeShape, limit: Int) throws {
        try MemoryCapExceeded.check("The edited cube", count: shape.elementCount, elementBytes: MemoryLayout<Float>.stride,
                                    cap: limit)
    }

    /// Applies `transform` to every pattern, tile by tile, into a cube of `outShape` (same scan).
    private static func perPattern(_ source: some CubeSource, outShape: CubeShape, calibration: Calibration,
                                   _ isCancelled: (@Sendable () -> Bool)?, _ progress: (@Sendable (Double) -> Void)?,
                                   _ transform: @Sendable ([Float]) -> [Float]) async throws -> EditedCube {
        let s = source.shape
        let dc = s.detectorCount
        let all = try await withInterruption(isCancelled) {
            var all = [Float](); all.reserveCapacity(outShape.elementCount)
            for range in try ScanTiling.automatic.ranges(for: s) {
                try checkInterrupted()
                let v = try await source.readScanTile(rows: range).values
                for p in 0..<(range.count * s.scanColumns) {
                    all.append(contentsOf: transform(Array(v[(p * dc)..<((p + 1) * dc)])))
                }
                progress?(Double(range.upperBound) / Double(s.scanRows))
            }
            return all
        }
        return EditedCube(cube: try MemoryCube(shape: outShape, values: all), calibration: calibration)
    }
}

private extension Float {
    var asDouble: Double { Double(self) }
}

// MARK: Fourier resampling (a self-contained addition beside the bilinear `resampleDetector`)

/// How ``CubeEditing/resampleDetectorFourier(of:_:options:calibration:memoryLimit:isCancelled:progress:)`` is told its size.
public enum FourierResampleSpecification: Sendable, Equatable {
    /// py4DSTEM `scale` (`resampling_factor` of `resample_data_diffraction(method="fourier")`, a single number for both axes):
    /// the output extent is `int(extent * scale)` (truncated toward zero), and the Q pixel size divides by `scale` itself.
    case scale(Double)
    /// py4DSTEM `output_size`; the Q pixel size divides by `rows / detector rows`.
    case outputSize(rows: Int, columns: Int)
}

/// The options of py4DSTEM's `fourier_resample` besides the size.
public struct FourierResampleOptions: Sendable, Equatable {
    /// `bandlimit_nyquist`: a Gaussian low-pass on the output spectrum with this width in Nyquist units (0.5 is the Nyquist
    /// frequency of both axes); `nil` leaves the spectrum as it is.
    public var bandlimitNyquist: Double? = nil
    /// `bandlimit_power`: the Gaussian's power law (higher is sharper).
    public var bandlimitPower: Double = 2
    /// `force_nonnegative`: negative output values become 0, after the filter.
    public var forceNonnegative: Bool = false
    /// `conserve_array_sums`: no `prod(out) / prod(in)` factor, so the sum of every pattern is conserved (not its mean).
    public var conserveSums: Bool = false
    public init(bandlimitNyquist: Double? = nil, bandlimitPower: Double = 2, forceNonnegative: Bool = false, conserveSums: Bool = false) {
        self.bandlimitNyquist = bandlimitNyquist; self.bandlimitPower = bandlimitPower
        self.forceNonnegative = forceNonnegative; self.conserveSums = conserveSums
    }
}

extension CubeEditing {
    /// `resample_Q(method="fourier")`: every pattern resized by zero-padding or cropping its Fourier spectrum
    /// (py4DSTEM `fourier_resample`), in Double with one rounding to Float32 at the end. The low frequencies keep their place
    /// (the first `(n + 1) / 2` and the last `n / 2` of the smaller extent), so an even extent's Nyquist row goes to the negative
    /// frequencies and is neither split nor doubled. The Q pixel size is updated as `resample_data_diffraction` does (see
    /// ``FourierResampleSpecification``); the origin is not.
    ///
    /// py4DSTEM transforms in single precision (NumPy 2 `fft2` of a Float32 array is complex64) and, unless the sums are
    /// conserved, multiplies by a NumPy float64 scalar, so its cube becomes float64 with single-precision values; this one is
    /// Float32 throughout, agreeing to single precision (relative 1e-6 of the largest value). `isCancelled` is asked before each
    /// tile and throws `CancellationError`; `progress` receives the fraction of scan rows done.
    public static func resampleDetectorFourier(of source: some CubeSource, _ spec: FourierResampleSpecification,
                                               options: FourierResampleOptions = FourierResampleOptions(),
                                               calibration: Calibration = Calibration(),
                                               memoryLimit: Int = CubeEditing.defaultMemoryLimit,
                                               isCancelled: (@Sendable () -> Bool)? = nil,
                                               progress: (@Sendable (Double) -> Void)? = nil) async throws -> EditedCube {
        let s = source.shape
        let (outRows, outColumns, factor) = try fourierOutput(rows: s.detectorRows, columns: s.detectorColumns, spec)
        let out = try CubeShape(scanRows: s.scanRows, scanColumns: s.scanColumns, detectorRows: outRows, detectorColumns: outColumns)
        try requireMemory(for: out, limit: memoryLimit)
        let plan = try FourierResamplePlan(rows: s.detectorRows, columns: s.detectorColumns, outputRows: outRows, outputColumns: outColumns,
                                           options: options)
        let inCount = s.detectorCount, outCount = outRows * outColumns
        let all = try await withInterruption(isCancelled) {
            var all = [Float](repeating: 0, count: out.elementCount)
            for range in try ScanTiling.automatic.ranges(for: s) {
                try checkInterrupted()
                let tile = try await source.readScanTile(rows: range).values
                let count = range.count * s.scanColumns, first = range.lowerBound * s.scanColumns
                tile.withUnsafeBufferPointer { input in
                    all.withUnsafeMutableBufferPointer { output in
                        let inBase = UnsafeSendable(UnsafeMutablePointer(mutating: input.baseAddress!))
                        let outBase = UnsafeSendable(output.baseAddress! + first * outCount)
                        DispatchQueue.concurrentPerform(iterations: count) { k in
                            var plane = [Double](repeating: 0, count: inCount)
                            for i in 0..<inCount { plane[i] = Double(inBase.pointer[k * inCount + i]) }
                            let resized = plan.resample(plane, narrowToFloat: true)
                            for i in 0..<outCount { outBase.pointer[k * outCount + i] = Float(resized[i]) }
                        }
                    }
                }
                progress?(Double(range.upperBound) / Double(s.scanRows))
            }
            return all
        }
        return EditedCube(cube: try MemoryCube(shape: out, values: all),
                          calibration: try calibration.afterResamplingDetector(rowFactor: factor))
    }

    /// `fourier_resample(array, output_size=...)` of one two-dimensional array (row-major `rows x columns`) to `outputRows x
    /// outputColumns`, entirely in Double: the float64 reference of ``resampleDetectorFourier(of:_:options:calibration:memoryLimit:isCancelled:progress:)``.
    public static func fourierResample(_ values: [Double], rows: Int, columns: Int, outputRows: Int, outputColumns: Int,
                                       options: FourierResampleOptions = FourierResampleOptions()) throws -> [Double] {
        let (expected, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard rows > 0, columns > 0, !overflow, values.count == expected else {
            throw CuboError.valueCountMismatch(expected: overflow ? Int.max : expected, received: values.count)
        }
        let plan = try FourierResamplePlan(rows: rows, columns: columns, outputRows: outputRows, outputColumns: outputColumns, options: options)
        return plan.resample(values, narrowToFloat: false)
    }

    /// The output extents (and the factor the pixel size divides by) that py4DSTEM derives from a scale or an output size.
    public static func fourierOutput(rows: Int, columns: Int, _ spec: FourierResampleSpecification) throws
        -> (rows: Int, columns: Int, factor: Double) {
        switch spec {
        case .scale(let f):
            guard f.isFinite, f > 0 else { throw CuboError.invalidView("the resampling scale must be positive, not \(f)") }
            let rf = (Double(rows) * f).rounded(.towardZero), cf = (Double(columns) * f).rounded(.towardZero)
            guard rf <= Double(FourierResamplePlan.maximumSide), cf <= Double(FourierResamplePlan.maximumSide) else {
                throw CuboError.invalidView("resampling a \(rows) x \(columns) detector by \(f) gives more than \(FourierResamplePlan.maximumSide) pixels along an axis")
            }
            let r = Int(rf), c = Int(cf)
            try FourierResamplePlan.requireOutput(rows: r, columns: c)
            guard r > 0, c > 0 else { throw CuboError.invalidView("resampling a \(rows) x \(columns) detector by \(f) leaves nothing") }
            return (r, c, f)
        case .outputSize(let r, let c):
            guard r > 0, c > 0 else { throw CuboError.invalidView("the output size \(r) x \(c) is empty") }
            try FourierResamplePlan.requireOutput(rows: r, columns: c)
            return (r, c, Double(r) / Double(rows))
        }
    }
}

private struct UnsafeSendable<T>: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<T>
    init(_ p: UnsafeMutablePointer<T>) { pointer = p }
}

/// The index maps, the optional low-pass and the transforms of one `fourier_resample` size pair, shared by every pattern.
fileprivate struct FourierResamplePlan: Sendable {
    let rows: Int, columns: Int, outputRows: Int, outputColumns: Int
    let rowMap: [(out: Int, source: Int)], columnMap: [(out: Int, source: Int)]
    let forward: FFT2D, inverse: FFT2D
    let filter: [Double]?
    let nonnegative: Bool
    let scaleOutput: Double?    // nil with conserved sums

    /// The longest output side and the most output pixels per pattern that are accepted (larger asks would trap or allocate
    /// without bound).
    static let maximumSide = 1 << 20
    static let maximumPixels = 1 << 26

    static func requireOutput(rows: Int, columns: Int) throws {
        let (pixels, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard rows <= maximumSide, columns <= maximumSide, !overflow, pixels <= maximumPixels else {
            throw CuboError.invalidView("the output size \(rows) x \(columns) is larger than \(maximumPixels) pixels")
        }
    }

    init(rows: Int, columns: Int, outputRows: Int, outputColumns: Int, options: FourierResampleOptions) throws {
        guard outputRows > 0, outputColumns > 0 else { throw CuboError.invalidView("the output size \(outputRows) x \(outputColumns) is empty") }
        try Self.requireOutput(rows: outputRows, columns: outputColumns)
        self.rows = rows; self.columns = columns; self.outputRows = outputRows; self.outputColumns = outputColumns
        rowMap = Self.axisMap(input: rows, output: outputRows)
        columnMap = Self.axisMap(input: columns, output: outputColumns)
        forward = FFT2D(rows: rows, columns: columns)
        inverse = FFT2D(rows: outputRows, columns: outputColumns)
        nonnegative = options.forceNonnegative
        scaleOutput = options.conserveSums ? nil : Double(outputRows * outputColumns) / Double(rows * columns)
        if let nyquist = options.bandlimitNyquist {
            guard nyquist.isFinite, nyquist > 0, options.bandlimitPower.isFinite, options.bandlimitPower > 0 else {
                throw CuboError.invalidView("the band limit needs a positive width and power")
            }
            let kx = Self.frequencies(outputRows), ky = Self.frequencies(outputColumns)
            var f = [Double](repeating: 0, count: outputRows * outputColumns)
            for r in 0..<outputRows { for c in 0..<outputColumns {
                let k2 = kx[r] * kx[r] + ky[c] * ky[c]
                f[r * outputColumns + c] = exp(pow(k2, options.bandlimitPower / 2) / (-2 * pow(nyquist, options.bandlimitPower)))
            } }
            filter = f
        } else {
            filter = nil
        }
    }

    /// `np.fft.fftfreq(n)`: `[0, 1, ..., (n - 1) // 2, -(n // 2), ..., -1] * (1 / n)`.
    static func frequencies(_ n: Int) -> [Double] {
        let positive = (n - 1) / 2 + 1
        let step = 1.0 / Double(n)
        return (0..<n).map { i in Double(i < positive ? i : i - n) * step }
    }

    /// Which output index takes which input index along one axis: the first `(m + 1) / 2` and the last `m / 2` of the smaller
    /// extent `m`, the head and the tail of the spectrum in FFT order.
    static func axisMap(input n: Int, output m: Int) -> [(out: Int, source: Int)] {
        if m == n { return (0..<n).map { ($0, $0) } }
        let small = min(n, m)
        let head = (small + 1) / 2, tail = small / 2
        var map = (0..<head).map { (out: $0, source: $0) }
        for k in 0..<tail { map.append((out: m - tail + k, source: n - tail + k)) }
        return map
    }

    /// One pattern. `narrowToFloat` rounds the inverse transform to Float32 before the nonnegative clamp and the scale, as
    /// py4DSTEM's `astype(dtype)` does; the Double reference leaves it out.
    func resample(_ plane: [Double], narrowToFloat: Bool) -> [Double] {
        var re = plane, im = [Double](repeating: 0, count: plane.count)
        forward.transform(&re, &im, inverse: false)
        var outRe = [Double](repeating: 0, count: outputRows * outputColumns), outIm = outRe
        for (ro, rs) in rowMap { for (co, cs) in columnMap {
            outRe[ro * outputColumns + co] = re[rs * columns + cs]
            outIm[ro * outputColumns + co] = im[rs * columns + cs]
        } }
        if let filter { for i in filter.indices { outRe[i] *= filter[i]; outIm[i] *= filter[i] } }
        inverse.transform(&outRe, &outIm, inverse: true)
        for i in outRe.indices {
            var v = narrowToFloat ? Double(Float(outRe[i])) : outRe[i]
            if nonnegative { v = max(v, 0) }
            if let scaleOutput { v *= scaleOutput }
            outRe[i] = v
        }
        return outRe
    }
}
