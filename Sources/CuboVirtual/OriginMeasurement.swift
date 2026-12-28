//
//  OriginMeasurement.swift
//  Per-position origins: py4DSTEM's get_origin (process/calibration/origin.py 222 at f050d207)
//  in Double: scipy's gaussian_filter (σ = r, truncate 4, mode nearest, rows then columns), the first argmax, and the centre
//  of mass of the pattern within r · rscale of it.
//
//  A Float32 reference implementation uses a CoM window without the Gaussian argmax; the kit follows py4DSTEM.
//

import CuboCore
import Foundation

/// An origin per scan position, in detector pixels, with its means (NumPy's `np.mean`, as py4DSTEM's calibration keeps).
public struct OriginMap: Sendable, Equatable {
    public let row: ScanImage
    public let column: ScanImage
    public let meanRow: Double
    public let meanColumn: Double

    public init(row: ScanImage, column: ScanImage) throws {
        guard row.scanRows == column.scanRows, row.scanColumns == column.scanColumns else {
            throw CuboVirtualError.originMapMismatch("the row and column maps differ in shape")
        }
        self.init(uncheckedRow: row, column: column)
    }

    private init(uncheckedRow row: ScanImage, column: ScanImage) {
        self.row = row
        self.column = column
        meanRow = NumPySum.mean(row.values)
        meanColumn = NumPySum.mean(column.values)
    }

    /// py4DSTEM's `remove_NaN`: every NaN of each map becomes NumPy's mean of that map's non-NaN values (±∞ included;
    /// NaN stays NaN when every value is NaN).
    public func replacingNaNWithMean() -> OriginMap {
        func filled(_ m: ScanImage) -> ScanImage {
            let fill = NumPySum.mean(m.values.filter { !$0.isNaN })
            return ScanImage(uncheckedRows: m.scanRows, columns: m.scanColumns, values: m.values.map { $0.isNaN ? fill : $0 },
                             path: m.path)
        }
        return OriginMap(uncheckedRow: filled(row), column: filled(column))   // the shapes of this map
    }
}

public enum OriginMeasurement {
    /// py4DSTEM's get_origin: `radius` defaults to the probe size of the maximum pattern (py4DSTEM's `dp_max` default).
    ///
    /// `progress` receives the fraction of scan rows done after each tile, ending at 1 (without a `radius` the pass for the
    /// maximum pattern counts as the first tenth); `isCancelled` is asked before each pattern and throws `CancellationError` (as
    /// does a cancelled task).
    public static func measure(of source: some CubeSource, radius: Double? = nil, radiusScale: Double = 1.2,
                               tiling: ScanTiling = .automatic, progress: (@Sendable (Double) -> Void)? = nil,
                               isCancelled: (@Sendable () -> Bool)? = nil) async throws -> (origins: OriginMap, radius: Double) {
        try await measure(of: source, radius: radius, radiusScale: radiusScale, scanMask: nil, tiling: tiling,
                          progress: progress, isCancelled: isCancelled)
    }

    /// get_origin with its scan `mask` and `fast_center`: origins only where `scanMask` is true
    /// (row-major over the scan), NaN elsewhere; with `fastCenter` the filtered argmax itself, no centre of mass. The radius
    /// default is the probe size of the whole cube's maximum pattern, as py4DSTEM's. `progress` and `isCancelled` as in
    /// ``measure(of:radius:radiusScale:tiling:progress:isCancelled:)``.
    public static func measure(of source: some CubeSource, radius: Double? = nil, radiusScale: Double = 1.2,
                               scanMask: [Bool]?, fastCenter: Bool = false,
                               tiling: ScanTiling = .automatic, progress: (@Sendable (Double) -> Void)? = nil,
                               isCancelled: (@Sendable () -> Bool)? = nil) async throws -> (origins: OriginMap, radius: Double) {
        try await withInterruption(isCancelled) {
            try await measured(source, radius, radiusScale, scanMask, fastCenter, tiling, progress)
        }
    }

    private static func measured(_ source: some CubeSource, _ radius: Double?, _ radiusScale: Double, _ scanMask: [Bool]?,
                                 _ fastCenter: Bool, _ tiling: ScanTiling, _ progress: (@Sendable (Double) -> Void)?)
        async throws -> (origins: OriginMap, radius: Double) {
        let shape = source.shape
        if let scanMask, scanMask.count != shape.scanCount {
            throw CuboVirtualError.maskLengthMismatch(expected: shape.scanCount, received: scanMask.count)
        }
        let r: Double
        if let radius { r = radius } else {
            let tenth: (@Sendable (Double) -> Void)? = if let progress { { progress($0 / 10) } } else { nil }
            let max = try await VirtualDiffraction.max(of: source, tiling: tiling, progress: tenth)
            r = try ProbeSize.estimate(max).radius
        }
        guard radiusScale > 0, radiusScale.isFinite else { throw CuboVirtualError.invalidRadius(radiusScale) }
        let qy = shape.detectorRows, qx = shape.detectorColumns, n = shape.detectorCount
        let filter = try GaussianFilter(sigma: r)
        var rows = [Double](repeating: 0, count: shape.scanCount), cols = rows
        let limit = r * radiusScale
        let start = radius == nil ? 0.1 : 0.0
        for range in try tiling.ranges(for: shape) {
            try checkInterrupted()
            let tile = try await source.readScanTile(rows: range)
            let first = range.lowerBound * shape.scanColumns
            for k in 0..<tile.positionCount {
                try checkInterrupted()
                if let scanMask, !scanMask[first + k] { rows[first + k] = .nan; cols[first + k] = .nan; continue }
                let p = (0..<n).map { Double(tile.values[k * n + $0]) }
                let g = filter.filtered(p, rows: qy, columns: qx)
                // np.argmax: the first maximum, or the first NaN if there is one (NaN compares as the largest)
                var best = 0
                if let nan = g.firstIndex(where: \.isNaN) { best = nan } else { for i in 1..<n where g[i] > g[best] { best = i } }
                let i0 = Double(best / qx), j0 = Double(best % qx)
                if fastCenter { rows[first + k] = i0; cols[first + k] = j0; continue }
                var s = Neumaier(), mr = Neumaier(), mc = Neumaier()
                for i in 0..<n {   // get_CoM(dp · mask): every pixel times its 0/1 weight, so a NaN anywhere is NaN
                    let di = Double(i / qx) - i0, dj = Double(i % qx) - j0
                    let v = p[i] * (hypot(di, dj) < limit ? 1.0 : 0.0)
                    s.add(v); mr.add(Double(i / qx) * v); mc.add(Double(i % qx) * v)
                }
                rows[first + k] = mr.value / s.value
                cols[first + k] = mc.value / s.value
            }
            let done = Double(range.upperBound) / Double(shape.scanRows)
            progress?(range.upperBound == shape.scanRows ? 1 : start + (1 - start) * done)
        }
        let img = { (v: [Double]) in ScanImage(uncheckedRows: shape.scanRows, columns: shape.scanColumns, values: v, path: .cpu) }
        return (try OriginMap(row: img(rows), column: img(cols)), r)
    }
}

/// scipy.ndimage.gaussian_filter in Double: kernel exp((−0.5/σ²)·t²), t = −R…R, R = int(4σ + 0.5), normalised by its
/// sum; one pass along the rows' axis then the columns', edge values repeated (mode nearest).
public struct GaussianFilter: Sendable {
    public let sigma: Double
    public let kernel: [Double]
    public var radius: Int { (kernel.count - 1) / 2 }

    /// σ must be positive, finite, with σ² representable (above about 1.5e-154) and a radius int(4σ + 0.5) below
    /// `maximumRadius` pixels (10⁶ by default: a guard against a runaway kernel, not a property of the filter; at most
    /// 10⁸, where the kernel alone holds 1.6 GB).
    public init(sigma: Double, maximumRadius: Int = 1_000_000) throws {
        guard maximumRadius > 0, maximumRadius <= 100_000_000 else {
            throw CuboVirtualError.invalidInput("the maximum radius must be from 1 to 10⁸ pixels (got \(maximumRadius))")
        }
        guard sigma > 0, sigma.isFinite, sigma * sigma >= Double.leastNormalMagnitude, 4.0 * sigma + 0.5 < Double(maximumRadius) else {
            throw CuboVirtualError.invalidRadius(sigma)
        }
        self.sigma = sigma
        kernel = SciPyKernels.gaussianWeights(sigma: sigma, radius: Int(4.0 * sigma + 0.5))   // phi_x / phi_x.sum()
    }

    /// How the filter reads past an edge.
    public enum Edge: Sendable, Hashable {
        /// scipy's `mode="nearest"`: the edge value repeated (a b c d | d d d).
        case nearest
        /// scipy's default `mode="reflect"`: half-sample symmetric (d c b a | a b c d | d c b a), folded repeatedly for a
        /// radius beyond the image.
        case reflect
    }

    /// Filters a `rows × columns` pattern (row-major) in scipy's order for a symmetric kernel (ni_filters.c
    /// NI_Correlate1D): the centre weight times the pixel, then (p[i − t] + p[i + t]) · k[t] for t = R down to 1. The
    /// pairing makes a mirror-symmetric pattern filter to exactly symmetric values, so exact ties stay ties. `edge` is
    /// scipy's `mode`; `.nearest` (the default) is the one the origin measurement uses. Throws `sizeMismatch` unless `p` holds
    /// `rows × columns` values, both positive.
    public func apply(_ p: [Double], rows: Int, columns: Int, edge: Edge = .nearest) throws -> [Double] {
        guard rows > 0, columns > 0, fills(p.count, rows: rows, columns: columns) else {
            throw CuboVirtualError.sizeMismatch(rows: rows, columns: columns, received: p.count)
        }
        return filtered(p, rows: rows, columns: columns, edge: edge)
    }

    /// `apply` for a pattern the kit cut to size itself.
    func filtered(_ p: [Double], rows: Int, columns: Int, edge: Edge = .nearest) -> [Double] {
        SciPyKernels.correlateSymmetric2D(p, rows: rows, columns: columns, weights: kernel,
                                          boundary: edge == .nearest ? .nearest : .reflect)
    }
}
