//
//  CPUReducers.swift
//  The reference path: Accelerate, Double accumulation, the same arithmetic whatever the
//  tiling, so the eager and lazy cubes and every tiling give the same bits.
//

import Accelerate
import CuboCore

enum CPUReducers {
    /// Virtual image: per position, the pattern widened to Double (vDSP_vspdp) and its dot product with the Double
    /// mask (vDSP_dotprD). Tiles partition the scan axis, so no tile boundary touches a position's sum.
    static func virtualImage(of source: some CubeSource, mask: [Float], tiling: ScanTiling,
                             progress: (@Sendable (Double) -> Void)?) async throws -> ScanImage {
        let shape = source.shape
        let n = shape.detectorCount
        let maskD = mask.map(Double.init)
        var out = [Double](repeating: 0, count: shape.scanCount)
        var pattern = [Double](repeating: 0, count: n)
        for range in try tiling.ranges(for: shape) {
            try checkInterrupted()
            let tile = try await source.readScanTile(rows: range)
            let first = range.lowerBound * shape.scanColumns
            tile.values.withUnsafeBufferPointer { values in
                maskD.withUnsafeBufferPointer { m in
                    pattern.withUnsafeMutableBufferPointer { p in
                        for k in 0..<tile.positionCount {
                            vDSP_vspdp(values.baseAddress! + k * n, 1, p.baseAddress!, 1, vDSP_Length(n))
                            var sum = 0.0
                            vDSP_dotprD(p.baseAddress!, 1, m.baseAddress!, 1, &sum, vDSP_Length(n))
                            out[first + k] = sum
                        }
                    }
                }
            }
            progress?(Double(range.upperBound) / Double(shape.scanRows))
        }
        return ScanImage(uncheckedRows: shape.scanRows, columns: shape.scanColumns, values: out, path: .cpu)
    }

    /// Mean and maximum pattern: per position in scan order, each pixel widened to Double and added with a compensated
    /// (TwoSum) sum, four pixels per SIMD step and four positions per pass with the running sum in registers (``CompensatedSum/addRows``, bit
    /// for bit the earlier scalar Neumaier loop); the maximum in Float32 (exact), seeded at −∞. The detector pixels are split into blocks that run on
    /// every core; each pixel is still added in scan order, so the result is bit for bit the single-thread one. `wantMean`
    /// and `wantMax` skip the statistic that is not asked for (its result is then empty values of the right length).
    static func meanAndMax(of source: some CubeSource, tiling: ScanTiling, wantMean: Bool = true, wantMax: Bool = true,
                           progress: (@Sendable (Double) -> Void)?) async throws -> (DetectorImage, DetectorImage) {
        let shape = source.shape
        let n = shape.detectorCount
        // −0 is the identity of IEEE addition (−0 + −0 = −0, −0 + x = x), so an all-(−0) column keeps its sign, as NumPy's.
        var sum = [Double](repeating: -0.0, count: n)
        var correction = [Double](repeating: -0.0, count: n)
        var maximum = [Float](repeating: -.infinity, count: n)
        // 128 pixels: 512 B of Float32 per position and 2 KiB of state, and 32 blocks per 4096 pixels, so every core (P and E)
        // takes part; 512-pixel blocks gave 8, which left most of an 18-core machine idle (CuboKit#7, `MeanMaxBench`).
        let blockSize = 128
        let blocks = (n + blockSize - 1) / blockSize
        for range in try tiling.ranges(for: shape) {
            try checkInterrupted()
            let positions = range.count * shape.scanColumns
            try await withTileValues(of: source, rows: range) { values in
                sum.withUnsafeMutableBufferPointer { s in
                    correction.withUnsafeMutableBufferPointer { c in
                        maximum.withUnsafeMutableBufferPointer { mx in
                            let vp = SharedBuffer(base: UnsafeMutablePointer(mutating: values))
                            let sp = SharedBuffer(base: s.baseAddress!), cp = SharedBuffer(base: c.baseAddress!)
                            let mp = SharedBuffer(base: mx.baseAddress!)
                            DispatchQueue.concurrentPerform(iterations: blocks) { b in
                                let lo = b * blockSize, hi = Swift.min(n, lo + blockSize)
                                var k = 0
                                while k < positions {
                                    let rows = Swift.min(4, positions - k), p = vp.base + k * n
                                    if wantMean {
                                        CompensatedSum.addRows(p + lo, stride: n, rows: rows, sum: sp.base + lo,
                                                               correction: cp.base + lo, count: hi - lo)
                                    }
                                    if wantMax {
                                        for r in 0..<rows {
                                            vDSP_vmax(mp.base + lo, 1, p + r * n + lo, 1, mp.base + lo, 1, vDSP_Length(hi - lo))
                                        }
                                    }
                                    k += rows
                                }
                            }
                        }
                    }
                }
            }
            progress?(Double(range.upperBound) / Double(shape.scanRows))
        }
        let count = Double(shape.scanCount)
        let mean = (0..<n).map { CompensatedSum.value(sum: sum[$0], correction: correction[$0]) / count }
        return (DetectorImage(uncheckedRows: shape.detectorRows, columns: shape.detectorColumns,
                              values: mean, path: .cpu),
                DetectorImage(uncheckedRows: shape.detectorRows, columns: shape.detectorColumns,
                              values: maximum.map(Double.init), path: .cpu))
    }
}
