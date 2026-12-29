//
//  IteratedWindowOrigin.swift
//  The origin estimator of mac4DSTEM's calibration (named, so a consumer can ask for it): a coarse argmax over bin-summed
//  blocks, then up to a few centre-of-mass refinements of a window re-centred on its own estimate. Float32 throughout, one
//  algorithm in two implementations (a Swift reference here, a Metal kernel in MetalReducers.swift) that agree within
//  relative 1e-5. py4DSTEM's estimator (OriginMeasurement.swift) stays the default; this is a deliberate variant:
//  a block-sum argmax in place of the Gaussian-filtered one, a window never smaller than r + margin pixels, boundary pixels
//  included, negative intensities clamped at 0, and non-finite pixels read as the median of their finite 8 neighbours.
//

import CuboCore
import Foundation

/// Which algorithm `OriginMeasurement.measure(of:radius:radiusScale:estimator:path:tiling:progress:isCancelled:)` runs.
public enum OriginEstimator: Sendable, Hashable {
    /// py4DSTEM's `get_origin` as `OriginMeasurement.measure(of:radius:radiusScale:tiling:progress:isCancelled:)` runs it: Double, the Gaussian
    /// argmax and one centre of mass. CPU only.
    case py4DSTEM
    /// The iterated-window estimator, in Float32. Coarse step: the brightest block of the pattern cut into `bin × bin`
    /// blocks, `bin = max(1, round(radius))` (`binnedCoarse: false` uses `bin = 1`, the brightest pixel), its centre
    /// `(first + last) / 2`. Refinement: up to `passes` centres of mass on the previous centre, over the pixels within
    /// `max(radius · radiusScale, radius + minimumMargin)` of it (boundary included), intensities clamped at 0; a pass with
    /// no mass keeps the last centre and stops, a pass that moves the centre by under 1e-4 pixel stops after taking it.
    /// Non-finite pixels read as the median of their finite 8 neighbours (0 when none). A pattern so bright that a Float32 sum
    /// overflows (values near 1e38) has no origin: NaN for both coordinates. `minimumMargin` is from 0 to below 10⁶ pixels.
    /// `seed` picks the coarse step (``IteratedWindowSeed``); the default is the block argmax described above.
    case iteratedWindow(passes: Int = 4, minimumMargin: Double = 1.5, binnedCoarse: Bool = true,
                        seed: IteratedWindowSeed = .brightestBlock)
}

/// Where the iterated window starts.
public enum IteratedWindowSeed: Sendable, Hashable {
    /// The brightest `bin × bin` block (`binnedCoarse`), the estimator's original seed. CPU and Metal. The grid is fixed, so a
    /// beam that lies across four blocks can lose to a weaker Bragg disk that fills one, and the passes then stay on that disk
    /// (#134): where Bragg disks reach about half the beam's height, start at `smoothedPeak`.
    case brightestBlock
    /// The pixel whose disk of radius `radius` (offsets with `dr² + dc² ≤ radius²`, clipped at the detector edge) holds
    /// the most counts, summed in Double after the same non-finite fill and clamping at 0 as the passes; ties go to the
    /// first pixel in raster order. It is the matched filter of a flat disk, so it collects the whole disk's counts
    /// where a block on a fixed grid collects a fraction of them, and a uniform background adds the same to every interior
    /// candidate (one within `radius` of an edge collects less). Use it at low dose (a few counts per pixel), where a block
    /// of background noise can outshine the block parts of the disk. It costs about `rows · columns · (2 radius + 1)`
    /// additions per pattern, which outweighs the passes. `binnedCoarse` is ignored (it still takes part in equality).
    /// CPU only: `path: .metal` throws `unsupportedOnMetal`.
    case brightestDisk
    /// The maximum of the pattern filtered with a Gaussian of sigma = `radius`, cut at 4 sigma, as py4DSTEM's `get_origin` starts,
    /// but with nothing outside the detector: py4DSTEM repeats the edge pixels there (`mode="nearest"`), which makes a Bragg disk
    /// that the edge cuts count for more than the beam. A beam whose own middle lies within about half a radius of the edge can
    /// lose to a strong Bragg disk instead (as it would lose its own other half in the passes).
    /// The filter runs on the sums of blocks of `Int(radius / 4)` pixels, at least 2 from a radius of 4 px and 1 below it, and a
    /// parabola through the best block and its neighbours gives the start. Two maxima within a few percent can change places.
    /// Non-finite pixels and negative intensities as in the passes; ties go to the first block in raster order. `binnedCoarse` is
    /// ignored (it still takes part in equality). CPU only: `path: .metal` throws `unsupportedOnMetal`.
    case smoothedPeak
}

/// The Float32 arithmetic of the iterated-window estimator, shared by the CPU path and the host side of the Metal path.
enum IteratedWindow {
    /// `value` unless non-finite, then the median of the finite 8 neighbours read from the original pattern.
    @inline(__always)
    static func filled(_ pat: UnsafeBufferPointer<Float>, _ row: Int, _ column: Int, _ rows: Int, _ columns: Int) -> Float {
        let v = pat[row * columns + column]
        if v.isFinite { return v }
        var nb: [Float] = []
        nb.reserveCapacity(8)
        for dr in -1...1 { for dc in -1...1 {
            if dr == 0 && dc == 0 { continue }
            let rr = row + dr, cc = column + dc
            if rr < 0 || rr >= rows || cc < 0 || cc >= columns { continue }
            let w = pat[rr * columns + cc]
            if !w.isFinite { continue }
            var i = nb.count
            nb.append(w)
            while i > 0 && nb[i - 1] > w { nb[i] = nb[i - 1]; i -= 1 }
            nb[i] = w
        } }
        let k = nb.count
        if k == 0 { return 0 }
        return k % 2 == 1 ? nb[k / 2] : 0.5 * (nb[k / 2 - 1] + nb[k / 2])
    }

    /// `IteratedWindowSeed.brightestDisk`: the pixel whose disk of radius `r` (dr² + dc² ≤ r², clipped at the edges) holds
    /// the most counts, the pattern filled and clamped at 0 as the passes read it, summed in Double through row prefix sums;
    /// the first such pixel in raster order.
    static func brightestDisk(_ pat: UnsafeBufferPointer<Float>, rows qy: Int, columns qx: Int, radius r: Float)
        -> (row: Float, column: Float) {
        // prefix[y * (qx + 1) + x] = sum of row y over columns 0..<x
        var prefix = [Double](repeating: 0, count: qy * (qx + 1))
        for y in 0..<qy {
            var s = 0.0
            for x in 0..<qx {
                s += Double(max(filled(pat, y, x, qy, qx), 0))
                prefix[y * (qx + 1) + x + 1] = s
            }
        }
        let rr = Double(r) * Double(r)
        let reach = min(Int(Double(r).rounded(.down)), max(qy, qx))   // a disk wider than the detector reaches no further
        // half-width of the disk's row at offset dy: the largest dx with dx² + dy² ≤ r²
        let half = (0...reach).map { dy -> Int in
            Int((rr - Double(dy * dy)).squareRoot().rounded(.down))
        }
        var best = -Double.greatestFiniteMagnitude
        var bestR = 0, bestC = 0
        for y in 0..<qy {
            for x in 0..<qx {
                var s = 0.0
                for dy in max(-reach, -y)...min(reach, qy - 1 - y) {
                    let yy = y + dy
                    let h = half[abs(dy)]
                    let x0 = max(0, x - h), x1 = min(qx - 1, x + h)
                    s += prefix[yy * (qx + 1) + x1 + 1] - prefix[yy * (qx + 1) + x0]
                }
                if s > best { best = s; bestR = y; bestC = x }
            }
        }
        return (Float(bestR), Float(bestC))
    }

    /// `IteratedWindowSeed.smoothedPeak`: where the block sums, filtered with a Gaussian of sigma = `r` pixels (cut at 4 sigma, zero
    /// outside the detector), are largest: the first such block in raster order, and within it the top of the parabola through it
    /// and its neighbours. Beside a ring the passes start from the beam's middle only if the start is that close. NaN when the filtered
    /// sums overflow: the first infinite block would only say where the overflow begins.
    static func smoothedPeak(_ pat: UnsafeBufferPointer<Float>, rows qy: Int, columns qx: Int, radius r: Float)
        -> (row: Float, column: Float) {
        let b = min(r < 4 ? 1 : max(2, Int(r / 4)), max(qy, qx))   // a block wider than the detector is the detector
        let ny = (qy + b - 1) / b, nx = (qx + b - 1) / b
        var blocks = [Float](repeating: 0, count: ny * nx)
        for y in 0..<qy {
            let line = (y / b) * nx
            for x in 0..<qx { blocks[line + x / b] += max(filled(pat, y, x, qy, qx), 0) }
        }
        // A radius wider than the detector smooths it flat: the reach stays bounded, whatever radius is asked for.
        let sigma = min(max(r / Float(b), 0.1), Float(max(ny, nx)))   // below 0.1 the filter is the identity
        let reach = Int(4 * sigma + 0.5)
        let weights = (0...reach).map { (d: Int) -> Float in exp(-Float(d * d) / (2 * sigma * sigma)) }
        // `out[x] += w * a[x]`, on raw memory so that it vectorizes: it runs `8 r / b` times per line and direction.
        func add(_ w: Float, _ a: UnsafePointer<Float>, to out: UnsafeMutablePointer<Float>) {
            for x in 0..<nx { out[x] += w * a[x] }
        }
        var across = [Float](repeating: 0, count: ny * nx)
        var line = [Float](repeating: 0, count: nx + 2 * reach)   // a line of blocks between `reach` zeros on either side
        for y in 0..<ny {
            for x in 0..<nx { line[reach + x] = blocks[y * nx + x] }
            line.withUnsafeBufferPointer { line in
                across.withUnsafeMutableBufferPointer { across in
                    for d in -reach...reach {
                        add(weights[abs(d)], line.baseAddress! + reach + d, to: across.baseAddress! + y * nx)
                    }
                }
            }
        }
        var smooth = [Float](repeating: 0, count: ny * nx)
        across.withUnsafeBufferPointer { across in
            smooth.withUnsafeMutableBufferPointer { smooth in
                for y in 0..<ny {
                    for k in max(0, y - reach)...min(ny - 1, y + reach) {
                        add(weights[abs(k - y)], across.baseAddress! + k * nx, to: smooth.baseAddress! + y * nx)
                    }
                }
            }
        }
        var best = 0
        for k in smooth.indices where smooth[k] > smooth[best] { best = k }
        guard smooth[best].isFinite else { return (.nan, .nan) }
        /// The middle of block `i` of `n` in pixels, moved to the top of the parabola through it and the blocks `step` before and after.
        func peak(_ i: Int, of n: Int, step: Int, size: Int) -> Float {
            var at = Float(i)
            if i > 0, i < n - 1 {
                let before = smooth[best - step], after = smooth[best + step], bend = before - 2 * smooth[best] + after
                if bend < 0 { at += min(max(0.5 * (before - after) / bend, -0.5), 0.5) }
            }
            return min((at + 0.5) * Float(b) - 0.5, Float(size - 1))
        }
        return (peak(best / nx, of: ny, step: nx, size: qy), peak(best % nx, of: nx, step: 1, size: qx))
    }

    /// One pattern: the centre (row, column) in detector pixels.
    static func origin(_ pat: UnsafeBufferPointer<Float>, rows qy: Int, columns qx: Int, radius r: Float, radiusScale: Float,
                       passes: Int, margin: Float, binned: Bool, seed: IteratedWindowSeed = .brightestBlock)
        -> (row: Float, column: Float) {
        let bin = binned ? max(1, Int(r.rounded())) : 1   // rounded(): half away from zero, as Metal's round
        var bestSum = -Float.greatestFiniteMagnitude
        var coarseR = 0.5 * Float(qy - 1), coarseC = 0.5 * Float(qx - 1)
        switch seed {
        case .brightestBlock: break
        case .brightestDisk: (coarseR, coarseC) = brightestDisk(pat, rows: qy, columns: qx, radius: r)
        case .smoothedPeak:
            (coarseR, coarseC) = smoothedPeak(pat, rows: qy, columns: qx, radius: r)
            if !(coarseR.isFinite && coarseC.isFinite) { return (.nan, .nan) }
        }
        var by = seed == .brightestBlock ? 0 : qy
        while by < qy {
            let yEnd = min(by + bin, qy)
            var bx = 0
            while bx < qx {
                let xEnd = min(bx + bin, qx)
                var s: Float = 0
                for y in by..<yEnd { for x in bx..<xEnd { s += filled(pat, y, x, qy, qx) } }
                if s > bestSum {
                    bestSum = s
                    coarseC = 0.5 * Float(bx + xEnd - 1)
                    coarseR = 0.5 * Float(by + yEnd - 1)
                }
                bx += bin
            }
            by += bin
        }
        let win = max(r * radiusScale, r + margin)
        let win2 = win * win
        var cr = coarseR, cc = coarseC
        var pass = 0
        while pass < passes {
            pass += 1
            let y0 = max(0, Int((cr - win).rounded(.down)))
            let y1 = min(qy - 1, Int((cr + win).rounded(.up)))
            let x0 = max(0, Int((cc - win).rounded(.down)))
            let x1 = min(qx - 1, Int((cc + win).rounded(.up)))
            var sumI: Float = 0, sumIX: Float = 0, sumIY: Float = 0
            if y0 <= y1 && x0 <= x1 {
                for y in y0...y1 {
                    let dy = Float(y) - cr
                    let dy2 = dy * dy
                    if dy2 > win2 { continue }
                    for x in x0...x1 {
                        let dx = Float(x) - cc
                        if dy2.addingProduct(dx, dx) > win2 { continue }
                        let v = max(filled(pat, y, x, qy, qx), 0)
                        sumI += v
                        sumIX = sumIX.addingProduct(v, Float(x))
                        sumIY = sumIY.addingProduct(v, Float(y))
                    }
                }
            }
            if !(sumI > 0) { break }
            let nc = sumIX / sumI, nr = sumIY / sumI
            // Counts near the top of Float32 overflow a sum: no centre can be told, and Int(_:) of the next pass's window would trap.
            if !sumI.isFinite || !nc.isFinite || !nr.isFinite { return (.nan, .nan) }
            let settled = abs(nc - cc) < 1e-4 && abs(nr - cr) < 1e-4
            cc = nc; cr = nr
            if settled { break }
        }
        return (cr, cc)
    }
}

extension OriginMeasurement {
    /// The origin of every scan position by a named `estimator`, as an `OriginMap` (row and column in detector pixels, each
    /// map's `path` the one that computed it). `radius` is the probe radius in pixels (for example `ProbeSize`'s).
    ///
    /// `.py4DSTEM` runs the measurement of `measure(of:radius:radiusScale:tiling:progress:isCancelled:)` (CPU only; `.metal` throws
    /// `unsupportedOnMetal`). `.iteratedWindow` runs the Float32 algorithm on the CPU or, with `path: .metal`, in the
    /// `cubo_measure_origin` kernel, one thread per position; the two agree within relative 1e-5 (their arithmetic is
    /// identical operation by operation; the Float32 results are widened to Double). The tiles are walked in scan order and
    /// cancellation is checked between them.
    public static func measure(of source: some CubeSource, radius: Double, radiusScale: Double = 1.2,
                               estimator: OriginEstimator, path: ComputePath = .cpu, tiling: ScanTiling = .automatic,
                               progress: (@Sendable (Double) -> Void)? = nil,
                               isCancelled: (@Sendable () -> Bool)? = nil) async throws -> OriginMap {
        try await withInterruption(isCancelled) {
            try await measureOrigins(of: source, radius: radius, radiusScale: radiusScale, estimator: estimator, path: path,
                                     tiling: tiling, progress: progress)
        }
    }

    private static func measureOrigins(of source: some CubeSource, radius: Double, radiusScale: Double,
                                       estimator: OriginEstimator, path: ComputePath, tiling: ScanTiling,
                                       progress: (@Sendable (Double) -> Void)?) async throws -> OriginMap {
        guard radius > 0, radius < 1e6 else { throw CuboVirtualError.invalidRadius(radius) }
        guard radiusScale > 0, radiusScale < 1e6, radius * radiusScale < 1e6 else { throw CuboVirtualError.invalidRadius(radiusScale) }
        switch estimator {
        case .py4DSTEM:
            guard path == .cpu else { throw CuboVirtualError.unsupportedOnMetal("The py4DSTEM origin estimator") }
            let (map, _) = try await measure(of: source, radius: radius, radiusScale: radiusScale, tiling: tiling, progress: progress)
            return map
        case .iteratedWindow(let passes, let minimumMargin, let binnedCoarse, let seed):
            guard passes >= 0, passes <= 1000 else { throw CuboVirtualError.invalidInput("the pass count must be from 0 to 1000 (got \(passes))") }
            if seed != .brightestBlock, path == .metal {
                throw CuboVirtualError.unsupportedOnMetal(
                    "The \(seed == .brightestDisk ? "brightest-disk" : "smoothed-peak") seed of the iterated-window origin")
            }
            guard minimumMargin >= 0, minimumMargin < 1e6 else {   // as the radius: beyond any detector, and Float32 would overflow
                throw CuboVirtualError.invalidInput("the minimum margin must be from 0 to below 10⁶ pixels (got \(minimumMargin))")
            }
            let shape = source.shape
            let qy = shape.detectorRows, qx = shape.detectorColumns, n = shape.detectorCount
            let r = Float(radius), scale = Float(radiusScale), margin = Float(minimumMargin)
            var rows = [Double](repeating: 0, count: shape.scanCount), cols = rows
            let metal = path == .metal ? try MetalReducers.context() : nil
            for range in try tiling.ranges(for: shape) {
                try checkInterrupted()
                let tile = try await source.readScanTile(rows: range)
                let first = range.lowerBound * shape.scanColumns
                let found: [(Float, Float)]
                if let metal {
                    found = try await MetalReducers.iteratedWindowOrigins(
                        metal, tile: tile.values, positions: tile.positionCount, shape: shape, radius: r, radiusScale: scale,
                        passes: passes, margin: margin, binned: binnedCoarse)
                } else {
                    let values = tile.values
                    found = parallelMap(tile.positionCount) { k in
                        values.withUnsafeBufferPointer { all in
                            let o = IteratedWindow.origin(UnsafeBufferPointer(rebasing: all[k * n..<(k + 1) * n]), rows: qy,
                                                          columns: qx, radius: r, radiusScale: scale, passes: passes,
                                                          margin: margin, binned: binnedCoarse, seed: seed)
                            return (o.row, o.column)
                        }
                    }
                }
                for k in found.indices { rows[first + k] = Double(found[k].0); cols[first + k] = Double(found[k].1) }
                progress?(Double(range.upperBound) / Double(shape.scanRows))
            }
            let img = { (v: [Double]) in ScanImage(uncheckedRows: shape.scanRows, columns: shape.scanColumns, values: v, path: path) }
            return try OriginMap(row: img(rows), column: img(cols))
        }
    }

    /// The scan indices of a strided sample: every n-th position, n the smallest step that keeps the count at or under
    /// `limit` and, when `patternBytes` is positive, under `budgetBytes / patternBytes` (at least one position).
    static func sensitivitySampleIndices(total: Int, limit: Int, patternBytes: Int, budgetBytes: Int) -> [Int] {
        guard total > 0, limit > 0 else { return [] }
        let byBytes = patternBytes > 0 ? max(1, budgetBytes / patternBytes) : limit
        let bound = Swift.min(limit, byBytes, total)
        let step = (total + bound - 1) / bound
        return Array(stride(from: 0, to: total, by: step))
    }

    /// How much the iterated-window estimate depends on the window: the median, over a strided sample of at most
    /// `sampleLimit` scan positions (and at most `sampleBudgetBytes` of gathered Float32 patterns, at least one position),
    /// of the distance in detector pixels between the origin at `radiusScale = shippedScale` and at `wideScale`, both
    /// `.iteratedWindow` with its defaults and `seed`. A quantity, not a verdict: a compact probe reads near 0, a probe with a ring
    /// outside its core moves with the window. Computed in Float32 as the estimator is (distance and median included);
    /// nil when `radius` or a scale is not positive and finite, or no distance is finite. `path` as in `measure`.
    public static func windowSensitivity(of source: some CubeSource, radius: Double, shippedScale: Double = 1.2,
                                         wideScale: Double = 2.5, sampleLimit: Int = 200,
                                         sampleBudgetBytes: Int = 256 << 20, seed: IteratedWindowSeed = .brightestBlock,
                                         path: ComputePath = .cpu) async throws -> Double? {
        let shape = source.shape
        let indices = sensitivitySampleIndices(total: shape.scanCount, limit: sampleLimit,
                                               patternBytes: shape.detectorCount * MemoryLayout<Float>.stride,
                                               budgetBytes: sampleBudgetBytes)
        guard !indices.isEmpty, radius.isFinite, radius > 0, shippedScale.isFinite, shippedScale > 0,
              wideScale.isFinite, wideScale > 0 else { return nil }
        var gathered = [Float]()
        gathered.reserveCapacity(indices.count * shape.detectorCount)
        for index in indices {
            try checkInterrupted()
            gathered.append(contentsOf: try await source.readPattern(row: index / shape.scanColumns,
                                                                     column: index % shape.scanColumns).values)
        }
        let sample = try MemoryCube(shape: try CubeShape([1, indices.count, shape.detectorRows, shape.detectorColumns]),
                                    values: gathered)
        func measured(_ scale: Double) async throws -> OriginMap {
            try await measure(of: sample, radius: radius, radiusScale: scale, estimator: .iteratedWindow(seed: seed), path: path)
        }
        let shipped = try await measured(shippedScale), wide = try await measured(wideScale)
        var distances: [Float] = []
        for i in 0..<indices.count {
            let dr = Float(wide.row.values[i]) - Float(shipped.row.values[i])
            let dc = Float(wide.column.values[i]) - Float(shipped.column.values[i])
            let d = (dr * dr + dc * dc).squareRoot()
            if d.isFinite { distances.append(d) }
        }
        guard !distances.isEmpty else { return nil }
        distances.sort()
        let m = distances.count / 2
        return Double(distances.count.isMultiple(of: 2) ? (distances[m - 1] + distances[m]) / 2 : distances[m])
    }
}
