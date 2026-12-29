import CuboCore
@testable import CuboPtycho
import Foundation
import Synchronization
import Testing

/// Ptychography that does not hold its amplitudes (CuboKit#101): held as Float32 or made again from the cube a tile at a time, the
/// result is that of the amplitudes in one array, bit for bit.
@Suite struct AmplitudeStreamTests {
    typealias Sizes = PositionBatches.Sizes

    /// Counts the reads, and runs `onRead` before each.
    actor CountingSource: CubeSource {
        nonisolated let shape: CubeShape
        private let cube: MemoryCube, onRead: @Sendable (Int) -> Void
        private(set) var tiles = [Range<Int>]()
        init(_ cube: MemoryCube, onRead: @escaping @Sendable (Int) -> Void = { _ in }) {
            self.cube = cube; shape = cube.shape; self.onRead = onRead
        }
        func readPattern(row: Int, column: Int) async throws -> DiffractionPattern { try await cube.readPattern(row: row, column: column) }
        func readScanTile(rows: Range<Int>) async throws -> ScanTile {
            tiles.append(rows); onRead(tiles.count)
            return try await cube.readScanTile(rows: rows)
        }
    }

    static let scan = (rows: 5, columns: 4), detector = (rows: 16, columns: 13), pixels = 16 * 13, stackBytes = 5 * 4 * 16 * 13 * 4

    /// A disk off the corner with structure and some negative counts.
    static func cube(_ change: (inout [Float]) -> Void = { _ in }) throws -> MemoryCube {
        var values = [Float]()
        for p in 0..<scan.rows * scan.columns { for r in 0..<detector.rows { for c in 0..<detector.columns {
            let y = Double(r) - 7.3 - 0.1 * Double(p % 3), x = Double(c) - 6.1, disk = 90 * exp(-(y * y + x * x) / 11)
            values.append(Float(disk * (1 + 0.3 * sin(Double(p + 3 * r + 5 * c))) + 0.8 * cos(Double(7 * r + 11 * c + p))))
        } } }
        change(&values)
        return try MemoryCube(shape: CubeShape(scanRows: scan.rows, scanColumns: scan.columns, detectorRows: detector.rows,
                                               detectorColumns: detector.columns), values: values)
    }

    static let origins: PtychographyOrigins = .perPosition(rows: (0..<20).map { 7.3 + 0.1 * Double($0 % 3) },
                                                           columns: (0..<20).map { 6.1 - 0.05 * Double($0 % 7) })

    static func start() throws -> (positions: [PtychographyPosition], object: PtychographyArray, probe: PtychographyArray) {
        let probe = (0..<pixels).map { k -> Double in
            let r = Double(k / detector.columns), c = Double(k % detector.columns)
            let y = min(r, Double(detector.rows) - r), x = min(c, Double(detector.columns) - c)
            return 3 * exp(-(y * y + x * x) / 12)
        }
        return (positions: (0..<20).map { PtychographyPosition(row: 9 + 3.4 * Double($0 / 4), column: 8 + 3.7 * Double($0 % 4)) },
                object: try PtychographyArray(rows: 34, columns: 31, real: [Double](repeating: 1, count: 34 * 31),
                                              imaginary: [Double](repeating: 0, count: 34 * 31)),
                probe: try PtychographyArray(rows: detector.rows, columns: detector.columns, real: probe,
                                             imaginary: [Double](repeating: 0, count: pixels)))
    }

    static func bits(_ r: SingleslicePtychography.Result) -> [UInt64] {
        [r.object.real, r.object.imaginary, r.probe.real, r.probe.imaginary, r.errors, r.positions.map(\.row), r.positions.map(\.column)].flatMap { $0.map(\.bitPattern) }
    }

    @Test(arguments: [PtychographyShift.bilinear, .cubicSpline], [PtychographyErrorNormalization.suppliedAmplitudeEnergy, .meanIntensity(700)])
    func heldAndStreamedGiveTheBitsOfTheArray(shift: PtychographyShift, normalization: PtychographyErrorNormalization) async throws {
        let cube = try Self.cube(), s = try Self.start()
        let array = try await PtychographyPreparation.amplitudes(from: cube, origins: Self.origins, shift: shift)
        #expect(array.meanIntensity != array.clippedMeanIntensity)       // some shifted values are negative
        func options(_ amplitudes: [Float]) throws -> SingleslicePtychography.Result {
            try SingleslicePtychography.reconstructSingle(
                amplitudes: amplitudes, positions: s.positions, object: s.object, probe: s.probe, iterations: 3,
                normalizationMinimum: 0.7, fixProbeCenterOfMass: true, errorNormalization: normalization)
        }
        let wanted = Self.bits(try options(array.values.map { Float($0) }))
        for memoryLimit in [Int.max, 0] { for tiling in [ScanTiling.automatic, .rows(1), .rows(2), .rows(5)] {
            for sizes in [nil, Sizes(batch: 1, workers: 1), Sizes(batch: 3, workers: 2)] {
                let (stream, result) = try await PositionBatches.$fixedSizes.withValue(sizes) {
                    let stream = try await PtychographyPreparation.amplitudeStream(from: cube, origins: Self.origins, shift: shift,
                                                                                   tiling: tiling, memoryLimit: memoryLimit)
                    return (stream, try await SingleslicePtychography.reconstructSingle(
                        amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe, iterations: 3,
                        normalizationMinimum: 0.7, fixProbeCenterOfMass: true, errorNormalization: normalization))
                }
                #expect(stream.isHeld == (memoryLimit > 0))
                #expect(stream.meanIntensity == array.meanIntensity && stream.clippedMeanIntensity == array.clippedMeanIntensity)
                #expect(Self.bits(result) == wanted)
            }
        } }
    }

    /// Every option reaches the streamed engine.
    @Test func theOptionsAreThoseOfTheArray() async throws {
        let cube = try Self.cube(), s = try Self.start(), support = (0..<Self.pixels).map { $0 % 13 < 6 || $0 % 13 > 8 }
        let array = try await PtychographyPreparation.amplitudes(from: cube, origins: Self.origins).values.map { Float($0) }
        let stream = try await PtychographyPreparation.amplitudeStream(from: cube, origins: Self.origins, tiling: .rows(2), memoryLimit: 0)
        for option in 0..<9 {
            let step = option == 0 ? 0.3 : 0.5, minimum = option == 1 ? 0.2 : 1, radius = option == 2 ? 0.3 : 0.5, width = option == 3 ? 0.2 : 0.05
            let shape = option == 2 || option == 3 || option == 4
            let a = try SingleslicePtychography.reconstructSingle(
                amplitudes: array, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, stepSize: step,
                normalizationMinimum: minimum, fixProbe: option == 5, purePhaseObject: option == 6, constrainObjectAmplitude: option != 7,
                constrainProbeAmplitude: shape, probeAmplitudeRelativeRadius: radius, probeAmplitudeRelativeWidth: width,
                fixProbeAperture: option == 8, probeSupportMask: option == 4 ? support : nil)
            let b = try await SingleslicePtychography.reconstructSingle(
                amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, stepSize: step,
                normalizationMinimum: minimum, fixProbe: option == 5, purePhaseObject: option == 6, constrainObjectAmplitude: option != 7,
                constrainProbeAmplitude: shape, probeAmplitudeRelativeRadius: radius, probeAmplitudeRelativeWidth: width,
                fixProbeAperture: option == 8, probeSupportMask: option == 4 ? support : nil)
            #expect(Self.bits(a) == Self.bits(b), "option \(option)")
        }
    }

    /// Held up to the byte limit, streamed past it: one read of the cube against one more per iteration.
    @Test func theLimitDecidesWhetherTheCubeIsReadAgain() async throws {
        let s = try Self.start()
        for (limit, held) in [(Self.stackBytes, true), (Self.stackBytes - 1, false)] {
            let source = CountingSource(try Self.cube()), first = Mutex([Double]()), second = Mutex([Int]())
            let stream = try await PtychographyPreparation.amplitudeStream(from: source, origins: Self.origins, tiling: .rows(2), memoryLimit: limit,
                                                                           progress: { value in first.withLock { $0.append(value) } })
            #expect(PtychographyAmplitudeStream.heldByteCount(for: source.shape) == Self.stackBytes)
            #expect(stream.isHeld == held && stream.positionCount == 20 && stream.detectorRows == 16 && stream.detectorColumns == 13)
            #expect(first.withLock { $0 } == [0.4, 0.8, 1])
            _ = try await SingleslicePtychography.reconstructSingle(
                amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe, iterations: 2,
                progress: { done, total in second.withLock { $0 += [done, total] } })
            #expect(second.withLock { $0 } == [1, 2, 2, 2])
            let pass = [0..<2, 2..<4, 4..<5]
            #expect(await source.tiles == (held ? pass : pass + pass + pass))
        }
    }

    @Test func cancelStopsBothPassesBetweenTiles() async throws {
        let s = try Self.start(), stop = Atomic(false)
        let source = CountingSource(try Self.cube()) { read in if read == 2 { stop.store(true, ordering: .relaxed) } }
        await #expect(throws: CancellationError.self) {
            _ = try await PtychographyPreparation.amplitudeStream(from: source, origins: Self.origins, tiling: .rows(1), memoryLimit: 0,
                                                                  isCancelled: { stop.load(ordering: .relaxed) })
        }
        #expect(await source.tiles.count == 2)
        stop.store(false, ordering: .relaxed)
        let later = CountingSource(try Self.cube()) { read in if read == 7 { stop.store(true, ordering: .relaxed) } }
        let stream = try await PtychographyPreparation.amplitudeStream(from: later, origins: Self.origins, tiling: .rows(1), memoryLimit: 0)
        await #expect(throws: CancellationError.self) {
            _ = try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe,
                                                                    isCancelled: { stop.load(ordering: .relaxed) })
        }
        #expect(await later.tiles.count == 7)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe)
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
    }

    /// Every question of the pass over the cube and of a reconstruction stops the work where it is asked, inside a tile and inside an
    /// iteration of held amplitudes too: once one is answered yes, no other is asked.
    @Test(arguments: [Int.max, 0], [1, 5]) func cancelIsAskedBeforeEveryBatch(memoryLimit: Int, tileRows: Int) async throws {
        let s = try Self.start(), cube = try Self.cube()
        func questions(cancelAt: Int, _ body: (@escaping @Sendable () -> Bool) async throws -> Void) async throws -> Int {
            let asked = Atomic(0)
            let ask: @Sendable () -> Bool = { asked.add(1, ordering: .relaxed).newValue == cancelAt }
            if cancelAt == 0 { try await body(ask) } else { await #expect(throws: CancellationError.self) { try await body(ask) } }
            return asked.load(ordering: .relaxed)
        }
        try await PositionBatches.$fixedSizes.withValue(Sizes(batch: 2, workers: 2)) {
            let first: (@escaping @Sendable () -> Bool) async throws -> Void = {
                _ = try await PtychographyPreparation.amplitudeStream(from: cube, origins: Self.origins, tiling: .rows(tileRows),
                                                                      memoryLimit: memoryLimit, isCancelled: $0)
            }
            let tiles = 5 / tileRows, batches = 10
            #expect(try await questions(cancelAt: 0, first) == 1 + tiles + batches)      // at the start, before each tile and each batch
            for k in 1...(1 + tiles + batches) { #expect(try await questions(cancelAt: k, first) == k) }

            let stream = try await PtychographyPreparation.amplitudeStream(from: cube, origins: Self.origins, tiling: .rows(tileRows),
                                                                           memoryLimit: memoryLimit)
            let second: (@escaping @Sendable () -> Bool) async throws -> Void = {
                _ = try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: s.positions, object: s.object,
                                                                        probe: s.probe, iterations: 2, isCancelled: $0)
            }
            // at the start, before each iteration, and in it before each batch and, streamed, what the pass over the cube asks
            let reading: Int = memoryLimit == 0 ? tiles + batches : 0, all: Int = 1 + 2 * (1 + batches + reading)
            #expect(try await questions(cancelAt: 0, second) == all)
            for k in 1...all { #expect(try await questions(cancelAt: k, second) == k) }
        }
    }

    /// Amplitudes in memory need the cube no more; streamed ones do.
    @Test func aHeldStreamLetsGoOfTheCube() async throws {
        for limit in [Int.max, 0] {
            var source: CountingSource? = CountingSource(try Self.cube())
            weak let seen = source
            let stream = try await PtychographyPreparation.amplitudeStream(from: source!, origins: Self.origins, memoryLimit: limit)
            source = nil
            #expect((seen == nil) == stream.isHeld)
            withExtendedLifetime(stream) {}
        }
    }

    @Test func unusableInputIsRefused() async throws {
        let bad = try Self.cube { $0[Self.pixels * 9 + 4] = .nan }, good = try Self.cube(), s = try Self.start()
        for memoryLimit in [Int.max, 0] {
            await #expect(throws: PtychographyError.self) {
                _ = try await PtychographyPreparation.amplitudeStream(from: bad, origins: Self.origins, memoryLimit: memoryLimit)
            }
        }
        await #expect(throws: PtychographyError.self) {
            _ = try await PtychographyPreparation.amplitudeStream(from: good, origins: .perPosition(rows: [1], columns: [1]))
        }
        await #expect(throws: PtychographyError.self) {
            _ = try await PtychographyPreparation.amplitudeStream(from: good, origins: .uniform(row: .nan, column: 0))
        }
        let stream = try await PtychographyPreparation.amplitudeStream(from: good, origins: Self.origins)
        let turned = try PtychographyArray(rows: 13, columns: 16, real: s.probe.real, imaginary: s.probe.imaginary)
        for (positions, probe, step) in [(Array(s.positions.dropLast()), s.probe, 0.5), (s.positions, turned, 0.5), (s.positions, s.probe, -1)] {
            await #expect(throws: PtychographyError.self) {
                _ = try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: positions, object: s.object, probe: probe,
                                                                        stepSize: step)
            }
        }
        // a pattern of zeros has no intensity to normalise to
        let dark = try await PtychographyPreparation.amplitudeStream(from: Self.cube { $0 = $0.map { _ in 0 } }, origins: Self.origins)
        await #expect(throws: PtychographyError.self) {
            _ = try await SingleslicePtychography.reconstructSingle(amplitudes: dark, positions: s.positions, object: s.object, probe: s.probe)
        }
    }

    /// The one-call preparation gives the positions, object and probe of `prepare`.
    @Test func prepareStreamIsPrepare() async throws {
        let cube = try Self.cube(), geometry = PtychographyScanGeometry(scanSamplingRow: 4, scanSamplingColumn: 5, rotation: 0.3)
        for options in [PtychographyPreparationOptions(), .mac4DSTEM(detectorRows: 16, detectorColumns: 13)] {
            let a = try await PtychographyPreparation.prepare(source: cube, origins: Self.origins, geometry: geometry, objectSamplingRow: 0.9,
                                                              objectSamplingColumn: 1.1, wavelength: 0.0197, semiangle: 9, options: options)
            let b = try await PtychographyPreparation.prepareStream(source: cube, origins: Self.origins, geometry: geometry, objectSamplingRow: 0.9,
                                                                    objectSamplingColumn: 1.1, wavelength: 0.0197, semiangle: 9, options: options,
                                                                    memoryLimit: 0)
            #expect(a.positions.map(\.row) == b.positions.map(\.row) && a.positions.map(\.column) == b.positions.map(\.column))
            #expect(a.object.real == b.object.real && a.object.rows == b.object.rows)
            #expect(a.probe.real == b.probe.real && a.probe.imaginary == b.probe.imaginary)
            #expect(a.amplitudes.errorNormalization == b.amplitudes.errorNormalization && !b.amplitudes.isHeld)
        }
    }
}
