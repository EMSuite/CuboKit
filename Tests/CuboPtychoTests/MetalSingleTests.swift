import CuboCore
@testable import CuboPtycho
import CuboVirtual
import Foundation
import Synchronization
import Testing

/// Where `path: .metal` runs: the Simulator has a Metal device, but MPSGraph does not work with it.
enum GraphPath {
    #if targetEnvironment(simulator)
    static let inSimulator = true
    #else
    static let inSimulator = false
    #endif
    static let runs = VirtualDiffraction.metalIsAvailable && !inSimulator
}

/// Single-slice ptychography with its transforms on the GPU (CuboKit#130), held to the Double path at the tolerances of the Float32
/// path on the CPU: object 1e-4, probe 1e-5 of its largest value, errors 1e-5 relative at whole-pixel positions and 1e-4 at fractional ones.
@Suite(.serialized, .enabled(if: GraphPath.runs, "no Metal device on this machine, or the Simulator's"))
struct MetalSingleTests {
    typealias Scene = SinglePrecisionTests.Scene
    typealias Sizes = PositionBatches.Sizes

    static func metal(_ s: Scene, iterations: Int = 3) throws -> SingleslicePtychography.Result {
        try SingleslicePtychography.reconstructSingle(amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.object,
                                                      probe: s.probe, iterations: iterations, path: .metal)
    }

    static func double(_ s: Scene, iterations: Int = 3) throws -> SingleslicePtychography.Result {
        try SingleslicePtychography.reconstruct(amplitudes: s.amplitudes, positions: s.positions, object: s.object, probe: s.probe, iterations: iterations)
    }

    @Test func wholePixelPositions() throws {
        let s = try SinglePrecisionTests.scene()
        SinglePrecisionTests.expectAgreement(try Self.double(s), try Self.metal(s), errors: 1e-5)
    }

    @Test func brightPatterns() throws {
        let s = try SinglePrecisionTests.scene().brighter(by: 1000)
        SinglePrecisionTests.expectAgreement(try Self.double(s), try Self.metal(s), errors: 1e-5)
    }

    /// Fractional positions, detectors that are not square, and lengths with prime factors up to 13.
    @Test(arguments: [(32, 48), (22, 21), (13, 26), (165, 40), (32, 21)])
    func fractionalPositions(rows: Int, columns: Int) throws {
        let s = try SinglePrecisionNonSquareTests.scene(rows: rows, columns: columns, size: 2 * max(rows, columns) + 40)
        SinglePrecisionTests.expectAgreement(try Self.double(s), try Self.metal(s), errors: 1e-4)
    }

    /// Patches that wrap around every edge of an object that is not square, and a detector whose first pattern is dark.
    @Test func patchesWrapAndDarkPatterns() throws {
        let inner = try SinglePrecisionNonSquareTests.scene(rows: 22, columns: 21, size: 60)
        let object = try PtychographyArray(rows: 41, columns: 37, real: [Double](repeating: 1, count: 41 * 37), imaginary: [Double](repeating: 0, count: 41 * 37))
        let positions = (0..<12).map { (place: Int) -> PtychographyPosition in
            let row: Double = 8.4 * Double(place / 4), column: Double = 13.7 * Double(place % 4)
            return PtychographyPosition(row: -3.3 + row, column: 38.6 - column)
        }
        var amplitudes = inner.amplitudes
        for k in 0..<22 * 21 { amplitudes[k] = 0 }
        let s = Scene(amplitudes: amplitudes, positions: positions, object: object, probe: inner.probe)
        SinglePrecisionTests.expectAgreement(try Self.double(s), try Self.metal(s), errors: 1e-4)
    }

    /// An empty object: every far field vanishes exactly and takes phase 0, as in the Double path.
    @Test func vanishingFarField() throws {
        let s = try SinglePrecisionTests.scene(), zeros = [Double](repeating: 0, count: s.object.real.count)
        let empty = Scene(amplitudes: s.amplitudes, positions: s.positions,
                          object: try PtychographyArray(rows: s.object.rows, columns: s.object.columns, real: zeros, imaginary: zeros), probe: s.probe)
        let result = try Self.metal(empty, iterations: 1)
        SinglePrecisionTests.expectAgreement(try Self.double(empty, iterations: 1), result, errors: 1e-5)
        #expect(result.object.real.map(abs).max()! > 0.1)      // the measured amplitudes went in
    }

    /// Every option, on the scene of the fractional positions.
    @Test(arguments: 0..<10)
    func options(option: Int) throws {
        let s = try SinglePrecisionNonSquareTests.scene(rows: 32, columns: 48, size: 96)
        let support = (0..<32 * 48).map { $0 % 48 < 15 || $0 % 48 > 33 }
        let step = option == 0 ? 0.3 : 0.5, minimum = option == 1 ? 0.6 : 1, radius = option == 2 ? 0.3 : 0.5, width = option == 3 ? 0.2 : 0.05
        let normalization: PtychographyErrorNormalization = option == 9 ? .meanIntensity(1.7) : .suppliedAmplitudeEnergy
        let a = try SingleslicePtychography.reconstruct(
            amplitudes: s.amplitudes, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, stepSize: step,
            normalizationMinimum: minimum, fixProbe: option == 5, purePhaseObject: option == 6, constrainObjectAmplitude: option != 7,
            fixProbeCenterOfMass: option == 9, constrainProbeAmplitude: (2...4).contains(option), probeAmplitudeRelativeRadius: radius,
            probeAmplitudeRelativeWidth: width, fixProbeAperture: option == 8, probeSupportMask: option == 4 ? support : nil,
            errorNormalization: normalization)
        let b = try SingleslicePtychography.reconstructSingle(
            amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, stepSize: step,
            normalizationMinimum: minimum, fixProbe: option == 5, purePhaseObject: option == 6, constrainObjectAmplitude: option != 7,
            fixProbeCenterOfMass: option == 9, constrainProbeAmplitude: (2...4).contains(option), probeAmplitudeRelativeRadius: radius,
            probeAmplitudeRelativeWidth: width, fixProbeAperture: option == 8, probeSupportMask: option == 4 ? support : nil,
            errorNormalization: normalization, path: .metal)
        SinglePrecisionTests.expectAgreement(a, b, errors: 1e-4, "option \(option)")
    }

    @Test func theSameInputGivesTheSameBits() throws {
        let s = try SinglePrecisionNonSquareTests.scene(rows: 32, columns: 48, size: 96)
        #expect(AmplitudeStreamTests.bits(try Self.metal(s)) == AmplitudeStreamTests.bits(try Self.metal(s)))
    }

    /// Batches that end early, batches that take turns in the two sets of buffers, one position at a time, one worker or several.
    @Test(arguments: [Sizes(batch: 1, workers: 1), Sizes(batch: 5, workers: 3), Sizes(batch: 12, workers: 64), Sizes(batch: 36, workers: 2)])
    func everyBatchSize(sizes: PositionBatches.Sizes) throws {
        let s = try SinglePrecisionTests.scene()
        let result = try PositionBatches.$fixedSizes.withValue(sizes) { try Self.metal(s) }
        SinglePrecisionTests.expectAgreement(try Self.double(s), result, errors: 1e-5)
    }

    @Test func theBatchFollowsTheMemory() {
        #expect(MetalSingleBatches.batchSize(count: 10_240, pixels: 64 * 64) == 256)
        #expect(MetalSingleBatches.batchSize(count: 257, pixels: 64 * 64) == 129)      // two batches alike, not 256 and 1
        #expect(MetalSingleBatches.batchSize(count: 40, pixels: 64 * 64) == 40)
        #expect(MetalSingleBatches.batchSize(count: 73, pixels: 256 * 256) == 73)      // 256 MB are 73 positions
        #expect(MetalSingleBatches.batchSize(count: 146, pixels: 256 * 256) == 73)
        #expect(MetalSingleBatches.batchSize(count: 147, pixels: 256 * 256) == 49)
        #expect(MetalSingleBatches.batchSize(count: 1, pixels: 64 * 64) == 1)
        #expect(MetalSingleBatches.batchSize(count: 10_000, pixels: 4096 * 4096) == 1)
    }

    /// The amplitudes held as Float32 and made again from a cube of the scene's intensities, a few scan rows at a time.
    @Test func heldAndStreamedAmplitudes() async throws {
        let s = try SinglePrecisionTests.scene(), d = SinglePrecisionTests.d
        let cube = try MemoryCube(shape: CubeShape(scanRows: 6, scanColumns: 6, detectorRows: d, detectorColumns: d),
                                  values: s.amplitudes.map { Float($0 * $0) })
        let reference = try Self.double(s)
        for (memoryLimit, tiling) in [(Int.max, ScanTiling.rows(6)), (0, .rows(1)), (0, .rows(4))] {
            let stream = try await PtychographyPreparation.amplitudeStream(from: cube, origins: .uniform(row: 0, column: 0), tiling: tiling,
                                                                           memoryLimit: memoryLimit)
            #expect(stream.isHeld == (memoryLimit > 0))
            let result = try await PositionBatches.$fixedSizes.withValue(Sizes(batch: 5, workers: 2)) {
                try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe,
                                                                    iterations: 3, path: .metal)
            }
            SinglePrecisionTests.expectAgreement(reference, result, errors: 1e-5)
        }
    }

    /// Asked before every batch: a stop comes through with a batch on the GPU, and the next reconstruction is not disturbed.
    @Test func cancelAndProgress() throws {
        let s = try SinglePrecisionTests.scene(), amplitudes = s.amplitudes.map { Float($0) }
        let asked = Mutex(0), seen = Mutex([Int]())
        func run(stopAt: Int) throws {
            asked.withLock { $0 = 0 }
            let isCancelled: @Sendable () -> Bool = { asked.withLock { (count: inout Int) -> Bool in count += 1; return count == stopAt } }
            let progress: @Sendable (Int, Int) -> Void = { done, total in seen.withLock { (all: inout [Int]) -> Void in all += [done, total] } }
            try PositionBatches.$fixedSizes.withValue(Sizes(batch: 5, workers: 2)) {
                _ = try SingleslicePtychography.reconstructSingle(
                    amplitudes: amplitudes, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, path: .metal,
                    isCancelled: isCancelled, progress: progress)
            }
        }
        try run(stopAt: 0)
        let questions: Int = asked.withLock { $0 }
        #expect(questions == 18)      // two iterations, each asked once and once for each of its eight batches
        #expect(seen.withLock { $0 } == [1, 2, 2, 2])
        for stop in 1...18 { #expect(throws: CancellationError.self) { try run(stopAt: stop) } }
        let reported: Int = seen.withLock { $0.count }
        #expect(reported == 22)      // 4 from the first run and 9 times 2: the stops in the second iteration come after the first was reported
        SinglePrecisionTests.expectAgreement(try Self.double(s), try Self.metal(s), errors: 1e-5)
    }

    @Test func refusals() throws {
        let s = try SinglePrecisionTests.scene()
        #expect(throws: PtychographyError.invalidInput) {
            try SingleslicePtychography.reconstructSingle(amplitudes: [1], positions: s.positions, object: s.object, probe: s.probe, path: .metal)
        }
        #expect(throws: PtychographyError.invalidInput) {      // a probe larger than the object
            try SingleslicePtychography.reconstructSingle(amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.probe,
                                                          probe: s.object, path: .metal)
        }
    }
}

/// Without a GPU, with one too old, or in the Simulator, `.metal` says so: it does not end the app and does not run on the CPU instead.
@Suite(.enabled(if: !GraphPath.runs, "this machine has a Metal device"))
struct NoMetalSingleTests {
    @Test func theErrorIsTyped() throws {
        let s = try SinglePrecisionTests.scene()
        var expected = CuboVirtualError.metal("the Simulator does not run Metal Performance Shaders Graph")
        if !GraphPath.inSimulator, case .failure(let reason) = UsableMetalDevice.shared { expected = reason }
        #expect(throws: expected) {
            try SingleslicePtychography.reconstructSingle(amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.object,
                                                          probe: s.probe, path: .metal)
        }
    }
}
