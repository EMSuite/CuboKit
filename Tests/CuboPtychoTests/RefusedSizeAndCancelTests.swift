import CuboCore
import Foundation
import Testing
@testable import CuboPtycho

// Sizes that trapped before (CuboKit#91), one test per site; and the engines, the position update and the amplitude pass learning
// that the caller wants to stop (#93).

private final class Log: @unchecked Sendable {
    private let lock = NSLock()
    private var asked = 0
    private var fractions: [Double] = []
    func ask() -> Int { lock.withLock { asked += 1; return asked } }
    func report(_ f: Double) { lock.withLock { fractions.append(f) } }
    var questions: Int { lock.withLock { asked } }
    var seen: [Double] { lock.withLock { fractions } }
}

@Suite struct RefusedSizeAndCancelTests {
    private let padding = PtychographyPadding(startRow: 0, startColumn: 0, extentRow: 0, extentColumn: 0)
    private let n = 8, side = 14
    private let positions = (0..<5).map { PtychographyPosition(row: 5 + 0.6 * Double($0), column: 7 - 0.4 * Double($0)) }

    @Test func scanPositionsMemory() {
        #expect(throws: MemoryCapExceeded.self) {
            _ = try PtychographyPreparation.scanPositions(scanRows: 1 << 30, scanColumns: 1 << 30,
                                                          geometry: .init(scanSamplingRow: 1, scanSamplingColumn: 1, rotation: 0, transpose: false),
                                                          objectSamplingRow: 1, objectSamplingColumn: 1, padding: padding)
        }
    }

    @Test func objectShapeExtent() {
        let vast = PtychographyPadding(startRow: 0, startColumn: 0, extentRow: 1e300, extentColumn: 0)
        #expect(throws: PtychographyError.self) {
            _ = try PtychographyPreparation.objectShape(positions: positions, detectorRows: 8, detectorColumns: 8, padding: vast)
        }
    }

    @Test func objectShapeMemory() throws {
        #expect(throws: MemoryCapExceeded.self) {
            _ = try PtychographyPreparation.objectShape(positions: [.init(row: 999_999, column: 999_999)], detectorRows: 8, detectorColumns: 8, padding: padding)
        }
        let shape = try PtychographyPreparation.objectShape(positions: positions, detectorRows: 8, detectorColumns: 8, padding: padding)
        #expect(shape == (8, 8))
    }

    @Test func probeSize() {
        #expect(throws: MemoryCapExceeded.self) {
            _ = try PtychographyProbe.build(rows: 1 << 30, columns: 1 << 30, rowSampling: 1, columnSampling: 1, wavelength: 0.02, cutoff: 0.02)
        }
    }

    @Test func propagatorSize() {
        #expect(throws: (any Error).self) {
            _ = try MultislicePtychography.propagators(rows: Int.max / 2, columns: 8, rowSampling: 1, columnSampling: 1, wavelength: 0.02, sliceThicknesses: [1])
        }
        let one = MemoryCapExceeded.defaultCap() / 16 / 2048     // columns of 2048 rows that fill the cap with one slice
        #expect(throws: MemoryCapExceeded.self) {
            _ = try MultislicePtychography.propagators(rows: 2048, columns: one, rowSampling: 1, columnSampling: 1, wavelength: 0.02, sliceThicknesses: [1, 1])
        }
    }

    // MARK: cancel and progress

    private func start() throws -> (amplitudes: [Double], object: PtychographyArray, probe: PtychographyArray) {
        let probe = try PtychographyProbe.build(rows: n, columns: n, rowSampling: 0.5, columnSampling: 0.5, wavelength: 0.02, cutoff: 0.012)
        let object = try PtychographyArray(rows: side, columns: side, real: [Double](repeating: 1, count: side * side),
                                           imaginary: [Double](repeating: 0, count: side * side))
        return ((0..<(positions.count * n * n)).map { 0.1 + abs(sin(Double($0))) }, object, probe)
    }

    /// Runs an engine to the end and stopped at its seventh question, both of 3 iterations over 5 positions.
    private func check(_ name: String, minimumQuestions: Int,
                       _ run: (_ cancel: (() -> Bool)?, _ progress: ((Int, Int) -> Void)?) throws -> [Double]) throws {
        var asked = 0, seen: [[Int]] = []
        let errors = try run({ asked += 1; return false }, { seen.append([$0, $1]) })
        #expect(seen == [[1, 3], [2, 3], [3, 3]], "\(name)")
        #expect(asked >= minimumQuestions, "\(name): \(asked) questions")
        #expect(try run(nil, nil) == errors, "\(name): the same result without the closures")
        asked = 0; seen = []
        #expect(throws: CancellationError.self, "\(name)") { _ = try run({ asked += 1; return asked == 7 }, { seen.append([$0, $1]) }) }
        #expect(asked == 7 && seen.count <= 2, "\(name): stopped at the question that said so")
    }

    @Test func mixedstate() throws {
        let s = try start()
        let probes = try MixedstatePtychography.initialProbes(from: s.probe, count: 2, seed: 0)
        try PositionBatches.$fixedSizes.withValue(.init(batch: 2, workers: 2)) {      // three batches per iteration
            try check("mixed state", minimumQuestions: 9) {
                try MixedstatePtychography.reconstruct(amplitudes: s.amplitudes, positions: positions, object: s.object, probes: probes, iterations: 3,
                                                       isCancelled: $0, progress: $1).errors
            }
        }
    }

    @Test func multislice() throws {
        let s = try start()
        let slices = try PtychographyStack([s.object, s.object])
        try PositionBatches.$fixedSizes.withValue(.init(batch: 2, workers: 2)) {
            try check("multislice", minimumQuestions: 9) {
                try MultislicePtychography.reconstruct(amplitudes: s.amplitudes, positions: positions, object: slices, probe: s.probe, sliceThicknesses: [20],
                                                       wavelength: 0.02, rowSampling: 0.5, columnSampling: 0.5, iterations: 3,
                                                       isCancelled: $0, progress: $1).errors
            }
        }
    }

    /// Per iteration the engine asks 1 + 2 times (before it, and before each batch, here 4 of the 5 patterns), the position update 2 more.
    @Test func positionUpdate() throws {
        let s = try start()
        try PositionBatches.$fixedSizes.withValue(.init(batch: 4, workers: 2)) {
            try check("position correction", minimumQuestions: 15) {
                try SingleslicePtychography.reconstruct(amplitudes: s.amplitudes, positions: positions, object: s.object, probe: s.probe, iterations: 3,
                                                        positionCorrection: .init(), isCancelled: $0, progress: $1).errors
            }
        }
    }

    private func cube() throws -> MemoryCube {
        let shape = try CubeShape(scanRows: 6, scanColumns: 3, detectorRows: 8, detectorColumns: 8)
        return try MemoryCube(shape: shape, values: (0..<shape.elementCount).map { Float(($0 * 7) % 23) })
    }

    @Test func amplitudes() async throws {
        let c = try cube(), log = Log()
        let a = try await PtychographyPreparation.amplitudes(from: c, origins: .uniform(row: 4, column: 4), tiling: .rows(2),
                                                             progress: { log.report($0) }, isCancelled: { _ = log.ask(); return false })
        let shares: [Double] = [2.0 / 6, 4.0 / 6, 1]
        #expect(log.seen == shares)
        #expect(log.questions >= 18, "asked before each pattern")
        #expect(try await PtychographyPreparation.amplitudes(from: c, origins: .uniform(row: 4, column: 4)).values == a.values)
        let stopped = Log()
        await #expect(throws: CancellationError.self) {
            _ = try await PtychographyPreparation.amplitudes(from: c, origins: .uniform(row: 4, column: 4), tiling: .rows(2),
                                                             progress: { stopped.report($0) }, isCancelled: { stopped.ask() == 4 })
        }
        #expect(stopped.seen.isEmpty && stopped.questions == 4)
    }

    @Test func prepareReportsStopsAndChecksTheGeometryFirst() async throws {
        let c = try cube(), log = Log()
        func prepare(sampling: Double, _ log: Log, cancelAt: Int) async throws -> PreparedPtychography {
            try await PtychographyPreparation.prepare(source: c, origins: .uniform(row: 4, column: 4),
                                                      geometry: .init(scanSamplingRow: 1, scanSamplingColumn: 1), objectSamplingRow: sampling,
                                                      objectSamplingColumn: sampling, wavelength: 0.02, semiangle: 12,
                                                      progress: { log.report($0) }, isCancelled: { log.ask() == cancelAt })
        }
        _ = try await prepare(sampling: 0.5, log, cancelAt: 0)
        #expect(log.seen.last == 1)
        await #expect(throws: CancellationError.self) { _ = try await prepare(sampling: 0.5, Log(), cancelAt: 3) }
        let slip = Log()
        await #expect(throws: MemoryCapExceeded.self) { _ = try await prepare(sampling: 1e-5, slip, cancelAt: 0) }
        #expect(slip.questions == 0, "refused before the cube is read")
    }

    /// The one-call preparation hands its limit to the amplitudes: 8 bytes a pixel and position.
    @Test func prepareKeepsToTheCallersLimit() async throws {
        let c = try cube(), bytes = c.shape.elementCount * 8
        func prepare(_ limit: Int) async throws -> PreparedPtychography {
            try await PtychographyPreparation.prepare(source: c, origins: .uniform(row: 4, column: 4), geometry: .init(scanSamplingRow: 1, scanSamplingColumn: 1),
                                                      objectSamplingRow: 0.5, objectSamplingColumn: 0.5, wavelength: 0.02, semiangle: 12, memoryLimit: limit)
        }
        await #expect(throws: Never.self) { _ = try await prepare(bytes) }
        let refused = await #expect(throws: MemoryCapExceeded.self) { _ = try await prepare(bytes - 1) }
        #expect(refused?.bytes == bytes && refused?.cap == bytes - 1)
    }
}
