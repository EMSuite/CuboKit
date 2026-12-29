import CuboCore
import Foundation

/// Corner-centred Float32 amplitudes of a cube for the Float32 engine, `[position][row][column]`, positions row-major over the scan:
/// held in memory when they fit, made again from the cube a tile at a time when they do not. Made by
/// ``PtychographyPreparation/amplitudeStream(from:origins:shift:tiling:memoryLimit:progress:isCancelled:)``.
///
/// A streamed reconstruction reads the cube once per iteration, so its time follows the file. Its memory follows the tile and not the
/// whole scan: a tile of the cube and one of amplitudes, both Float32 and at least one scan row whatever the byte limit, two
/// batches of at most 256 MB each (the engine's and the one that makes the amplitudes) and the object. A held stream lets go of the
/// cube; a streamed one keeps its source, which must give the same values in every pass, because the mean intensities are those of the
/// first. A read that fails ends the reconstruction with its error. The values are those of ``PtychographyAmplitudes`` rounded to Float32.
public struct PtychographyAmplitudeStream: Sendable {
    /// Number of scan positions and detector shape.
    public let positionCount: Int, detectorRows: Int, detectorColumns: Int
    /// Mean over positions of the summed shifted intensity, negative values included (py4DSTEM `mean_intensity`).
    public let meanIntensity: Double
    /// The same sum with negative shifted values set to zero first (the app's `meanIntensity`).
    public let clippedMeanIntensity: Double
    /// py4DSTEM's error normalisation for the engines: `.meanIntensity(meanIntensity)`.
    public var errorNormalization: PtychographyErrorNormalization { .meanIntensity(meanIntensity) }
    /// Whether the amplitudes are held in memory; otherwise every iteration reads the cube.
    public var isHeld: Bool { if case .held = storage { true } else { false } }
    /// The bytes that holding the amplitudes of a cube of `shape` takes: what decides, against the limit, whether they are held.
    public static func heldByteCount(for shape: CubeShape) -> Int {
        let bytes = shape.elementCount.multipliedReportingOverflow(by: MemoryLayout<Float>.stride)
        return bytes.overflow ? .max : bytes.partialValue
    }

    /// The sum of the squared Float32 amplitudes.
    let energy: Double
    private enum Storage { case held([Float]), streamed(AmplitudePass) }
    private let storage: Storage

    init(_ pass: AmplitudePass, memoryLimit: Int, progress: (@Sendable (Double) -> Void)?) async throws {
        let count = pass.positionCount, n = pass.rows * pass.columns
        var stack = Self.heldByteCount(for: pass.source.shape) <= memoryLimit ? [Float](repeating: 0, count: count * n) : nil
        var sums = AmplitudePass.Sums()
        for rows in pass.ranges {
            let first = rows.lowerBound * pass.scanColumns
            if stack != nil {
                try await pass.fill(rows, &stack!, at: first * n, &sums)
            } else {
                var tile = [Float](repeating: 0, count: rows.count * pass.scanColumns * n)
                try await pass.fill(rows, &tile, at: 0, &sums)
            }
            progress?(Double(rows.upperBound) / Double(pass.scanRows))
        }
        positionCount = count; detectorRows = pass.rows; detectorColumns = pass.columns
        meanIntensity = sums.total / Double(count); clippedMeanIntensity = sums.clipped / Double(count); energy = sums.energy
        storage = if let stack { .held(stack) } else { .streamed(pass) }
    }

    /// The most positions ``forEachTile(_:)`` hands over at once.
    var largestTile: Int {
        switch storage {
        case .held: positionCount
        case .streamed(let pass): pass.scanColumns * (pass.ranges.map(\.count).max() ?? 0)
        }
    }

    /// Calls `body` with consecutive positions and their amplitudes, in scan order.
    func forEachTile(_ body: (_ positions: Range<Int>, _ values: UnsafePointer<Float>) throws -> Void) async throws {
        let pass: AmplitudePass
        switch storage {
        case .held(let values):
            try values.withUnsafeBufferPointer { try body(0..<positionCount, $0.baseAddress!) }
            return
        case .streamed(let source): pass = source
        }
        let n = detectorRows * detectorColumns
        var tile = [Float]()
        for rows in pass.ranges {
            let first = rows.lowerBound * pass.scanColumns, count = rows.count * pass.scanColumns
            if tile.count != count * n { tile = [Float](repeating: 0, count: count * n) }
            var ignored = AmplitudePass.Sums()
            try await pass.fill(rows, &tile, at: 0, &ignored)
            try tile.withUnsafeBufferPointer { try body(first..<first + count, $0.baseAddress!) }
        }
    }
}

/// One pass over a cube that shifts every pattern to the corner and takes the root of the clipped values, on every core.
struct AmplitudePass: Sendable {
    /// Over every pixel in scan order, as ``PtychographyPreparation/amplitudes(from:origins:shift:tiling:maxBytes:progress:isCancelled:)`` adds them.
    struct Sums: Sendable { var total = 0.0, clipped = 0.0, energy = 0.0 }

    let source: any CubeSource, shift: PtychographyShift, ranges: [Range<Int>]
    let rows: Int, columns: Int, scanRows: Int, scanColumns: Int
    let origins: ResolvedOrigins
    private let fft: FFT2D
    var positionCount: Int { scanRows * scanColumns }

    init(_ source: any CubeSource, _ origins: PtychographyOrigins, _ shift: PtychographyShift, _ tiling: ScanTiling) throws {
        let shape = source.shape
        self.origins = try ResolvedOrigins(origins, shape: shape)
        self.source = source; self.shift = shift; ranges = try tiling.ranges(for: shape)
        rows = shape.detectorRows; columns = shape.detectorColumns; scanRows = shape.scanRows; scanColumns = shape.scanColumns
        fft = FFT2D(rows: rows, columns: columns)
    }

    /// Writes the amplitudes of the scan rows `scan` to `out` from the element `offset` on and adds to `sums`.
    func fill(_ scan: Range<Int>, _ out: inout [Float], at offset: Int, _ sums: inout Sums) async throws {
        try checkInterrupted()
        let tile = try await source.readScanTile(rows: scan)
        let rows = rows, columns = columns, n = rows * columns, first = scan.lowerBound * scanColumns, count = scan.count * scanColumns
        guard tile.values.count == count * n, tile.values.allSatisfy({ $0.isFinite }) else { throw PtychographyError.invalidInput }
        // per position: the shifted pattern and the arrays of the interpolation
        let batches = PositionBatches(count: count, bytesPerPosition: 80 * n), stride = PositionBatches.stride(n)
        let shifted = OwnedBuffer<Double>(batches.size * stride), added = OwnedBuffer<Double>(3)
        defer { shifted.free(); added.free() }
        added.pointer[0] = sums.total; added.pointer[1] = sums.clipped; added.pointer[2] = sums.energy
        let shift = shift, fft = fft, origins = origins
        try out.withUnsafeMutableBufferPointer { out in
            let out = SharedFloats(base: out.baseAddress! + offset)
            try batches.run(check: checkInterrupted, transform: { local, slot, _ in
                let pattern = tile.values.withUnsafeBufferPointer { v in (0..<n).map { Double(v[local * n + $0]) } }
                let moved = shiftPattern(pattern, rows: rows, columns: columns, originRow: origins.rows[first + local],
                                         originColumn: origins.columns[first + local], method: shift, fft: fft)
                let kept = shifted.pointer + slot * stride, amplitudes = out.base + local * n
                for k in 0..<n { kept[k] = moved[k]; amplitudes[k] = Float(max(moved[k], 0).squareRoot()) }
            }, parts: 1, add: { batch, _ in      // one running sum over every pixel, the same whatever the tiling
                var total = added.pointer[0], clipped = added.pointer[1], energy = added.pointer[2]
                for (slot, local) in batch.enumerated() {
                    let kept = shifted.pointer + slot * stride, amplitudes = out.base + local * n
                    for k in 0..<n {
                        total += kept[k]; clipped += max(kept[k], 0)
                        energy += Double(amplitudes[k]) * Double(amplitudes[k])
                    }
                }
                added.pointer[0] = total; added.pointer[1] = clipped; added.pointer[2] = energy
            })
        }
        sums = Sums(total: added.pointer[0], clipped: added.pointer[1], energy: added.pointer[2])
    }
}

/// One checked origin for every scan position.
struct ResolvedOrigins: Sendable {
    let rows: [Double], columns: [Double]
    init(_ origins: PtychographyOrigins, shape: CubeShape) throws {
        let count = shape.scanRows * shape.scanColumns
        guard count > 0, count <= Int.max / (shape.detectorRows * shape.detectorColumns), shape.detectorRows > 1,
              shape.detectorColumns > 1 else { throw PtychographyError.invalidInput }
        switch origins {
        case .uniform(let r, let c):
            rows = [Double](repeating: r, count: count); columns = [Double](repeating: c, count: count)
        case .perPosition(let r, let c):
            rows = r; columns = c
        }
        guard rows.count == count, columns.count == count, rows.allSatisfy({ $0.isFinite && abs($0) < 1e9 }),
              columns.allSatisfy({ $0.isFinite && abs($0) < 1e9 }) else { throw PtychographyError.invalidInput }
    }
}

/// Floats the workers write, each its own part.
private struct SharedFloats: @unchecked Sendable { let base: UnsafeMutablePointer<Float> }
