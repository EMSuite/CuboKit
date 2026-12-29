import CuboCore
@testable import CuboPtycho
import CuboVirtual
import Foundation
import Synchronization
import Testing

/// Position correction in Float32 (CuboKit#130), on the CPU and on the GPU, against the Double path and py4DSTEM's pins.
@Suite struct PositionCorrectionSingleTests {
    typealias Scene = SinglePrecisionTests.Scene

    static let paths: [ComputePath] = GraphPath.runs ? [.cpu, .metal] : [.cpu]

    /// The scene of the Float32 tests, whose positions start up to 0.3 pixels from those of the data, and its object after 20 iterations
    /// without a correction. On the starting object of ones a step to the next pixel changes nothing, and the moves are arbitrary.
    static func scene() throws -> Scene {
        let s = try SinglePrecisionTests.scene()
        let positions = s.positions.enumerated().map { (index: Int, p: PtychographyPosition) -> PtychographyPosition in
            let row: Double = 0.3 * sin(Double(3 * index + 1)), column: Double = 0.3 * cos(Double(5 * index))
            return PtychographyPosition(row: p.row + row, column: p.column + column)
        }
        let object = try SingleslicePtychography.reconstruct(amplitudes: s.amplitudes, positions: positions, object: s.object, probe: s.probe,
                                                             iterations: 20, fixProbe: true).object
        return Scene(amplitudes: s.amplitudes, positions: positions, object: object, probe: s.probe)
    }

    static func largest(_ a: [Double], _ b: [Double]) -> Double {
        a.count == b.count && b.allSatisfy(\.isFinite) ? zip(a, b).map { abs($0 - $1) }.max()! : .infinity
    }
    static func gap(_ a: [PtychographyPosition], _ b: [PtychographyPosition]) -> Double {
        max(largest(a.map(\.row), b.map(\.row)), largest(a.map(\.column), b.map(\.column)))
    }

    /// The Double path, or a Float32 one.
    static func run(_ s: Scene, _ path: ComputePath?, correction: PtychographyPositionCorrection? = .init(), iterations: Int = 3,
                    sizes: PositionBatches.Sizes? = nil) throws -> SingleslicePtychography.Result {
        try PositionBatches.$fixedSizes.withValue(sizes) {
            guard let path else {
                return try SingleslicePtychography.reconstruct(amplitudes: s.amplitudes, positions: s.positions, object: s.object, probe: s.probe,
                                                               iterations: iterations, positionCorrection: correction)
            }
            return try SingleslicePtychography.reconstructSingle(
                amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.object, probe: s.probe, iterations: iterations,
                positionCorrection: correction, path: path)
        }
    }

    /// Against the Double path: positions 1e-3 pixels, object, probe and errors at the tolerances of the Float32 path. The error of a move
    /// is that of the sums times the condition number of its two equations, so some positions agree to 1e-7 pixels and others less well.
    @Test(arguments: paths, [1.0, 1000]) func agreesWithDouble(path: ComputePath, brightness: Double) throws {
        let s = try Self.scene().brighter(by: brightness)
        let reference = try Self.run(s, nil), result = try Self.run(s, path)
        let difference = Self.gap(reference.positions, result.positions)
        print("POSITIONS Float32 against Double, \(path), \(brightness): \(difference), moved by up to \(Self.gap(reference.positions, s.positions))")
        #expect(difference < 1e-3)
        SinglePrecisionTests.expectAgreement(reference, result, errors: 1e-4)
    }

    /// Patches that wrap around the edges of an object that is not square, under detectors that are not square either. The data are the
    /// far fields of an object with detail in every direction, taken up to 0.3 pixels from where the positions start. The centres reach the
    /// object's last row and column, from which a step goes back to the first, and one lies outside. The updated object passes the
    /// amplitude cap in places, so the correction must come before it.
    @Test(arguments: paths, PositionBatchesTests.detectors) func patchesWrap(path: ComputePath, detector: (Int, Int)) throws {
        let (rows, columns) = detector, objectRows = 53, objectColumns = 61, n = rows * columns, fft = FFT2D(rows: rows, columns: columns)
        func object(_ contrast: Double) throws -> PtychographyArray {
            let phase = (0..<objectRows * objectColumns).map { (j: Int) -> Double in
                let row: Int = j / objectColumns, column: Int = j % objectColumns
                let r: Double = 2 * Double.pi * Double(row) / Double(objectRows), c: Double = 2 * Double.pi * Double(column) / Double(objectColumns)
                let first: Double = sin(7 * r) * cos(5 * c), second: Double = sin(4 * r - 9 * c)
                return contrast * (first + 0.6 * second)
            }
            return try PtychographyArray(rows: objectRows, columns: objectColumns, real: phase.map { cos($0) }, imaginary: phase.map { sin($0) })
        }
        let truth = try object(0.6), probe = try PositionBatchesTests.scene(detector).probe
        var amplitudes = [Double](), positions = [PtychographyPosition]()
        for index in 0..<30 {
            let row = 13 * (index / 6) - (index == 29 ? objectRows : 0), column = 12 * (index % 6)
            let rowError: Double = 0.3 * sin(Double(index)), columnError: Double = 0.3 * cos(Double(2 * index))
            positions.append(PtychographyPosition(row: Double(row) + rowError, column: Double(column) + columnError))
            var re = [Double](repeating: 0, count: n), im = re
            for k in 0..<n {
                let r = k / columns, c = k % columns
                let dr: Int = r < (rows + 1) / 2 ? r : r - rows, dc: Int = c < (columns + 1) / 2 ? c : c - columns
                let or: Int = (row + dr + 2 * objectRows) % objectRows, oc: Int = (column + dc + objectColumns) % objectColumns
                let a = truth.real[or * objectColumns + oc], b = truth.imaginary[or * objectColumns + oc]
                re[k] = probe.real[k] * a - probe.imaginary[k] * b; im[k] = probe.real[k] * b + probe.imaginary[k] * a
            }
            fft.transform(&re, &im, inverse: false)
            amplitudes += zip(re, im).map { hypot($0, $1) }
        }
        let s = Scene(amplitudes: amplitudes, positions: positions, object: try object(0.57), probe: probe)
        let reference = try Self.run(s, nil), result = try Self.run(s, path)
        let difference = Self.gap(reference.positions, result.positions)
        print("POSITIONS wrap \(detector) \(path): \(difference), moved by up to \(Self.gap(reference.positions, s.positions))")
        #expect(difference < 2e-5)
        SinglePrecisionTests.expectAgreement(reference, result, errors: 1e-4)
        func distanceToTheData(_ all: [PtychographyPosition]) -> Double {
            var sum = 0.0
            for p in all { sum += hypot(p.row - p.row.rounded(), p.column - p.column.rounded()) }
            return sum / Double(all.count)
        }
        #expect(distanceToTheData(result.positions) < 0.5 * distanceToTheData(positions))
    }

    /// The constraints of the probe go on as without a correction.
    @Test(arguments: paths) func theProbeConstraintsStay(path: ComputePath) throws {
        let s = try Self.scene(), correction = PtychographyPositionCorrection(constrainCenterOfMass: true)
        // a stripe through the disk is masked, which no other constraint does
        let rows = s.probe.rows, columns = s.probe.columns
        let mask = (0..<rows * columns).map { (k: Int) -> Bool in k % columns != 5 }
        let reference = try SingleslicePtychography.reconstruct(
            amplitudes: s.amplitudes, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, fixProbeCenterOfMass: true,
            constrainProbeAmplitude: true, probeAmplitudeRelativeRadius: 0.3, fixProbeAperture: true, probeSupportMask: mask, positionCorrection: correction)
        let result = try SingleslicePtychography.reconstructSingle(
            amplitudes: s.amplitudes.map { Float($0) }, positions: s.positions, object: s.object, probe: s.probe, iterations: 2, fixProbeCenterOfMass: true,
            constrainProbeAmplitude: true, probeAmplitudeRelativeRadius: 0.3, fixProbeAperture: true, probeSupportMask: mask, positionCorrection: correction, path: path)
        for row in 0..<rows { #expect(result.probe.real[row * columns + 5] == 0 && result.probe.imaginary[row * columns + 5] == 0) }
        #expect(Self.gap(reference.positions, result.positions) < 1e-3)
        SinglePrecisionTests.expectAgreement(reference, result, errors: 1e-4)
        #expect(Self.largest(try Self.run(s, nil, correction: correction, iterations: 2).probe.real, reference.probe.real) > 1e-3)
    }

    /// Nothing to compare: the positions stay.
    @Test(arguments: paths) func aProbeOfZeros(path: ComputePath) throws {
        let s = try Self.scene().brighter(by: 0), bright = try Self.scene().amplitudes
        let dark = Scene(amplitudes: bright, positions: s.positions, object: s.object, probe: s.probe)
        let result = try Self.run(dark, path, iterations: 1)
        #expect(Self.gap(dark.positions, result.positions) == 0)
        #expect(result.object.real.allSatisfy(\.isFinite) && result.probe.real.allSatisfy(\.isFinite))
    }

    /// The unit of the amplitudes carried by the object in place of the probe.
    @Test(arguments: paths) func aBrightObject(path: ComputePath) throws {
        let s = try Self.scene(), factor = 1e12, amplitudes = s.amplitudes.map { $0 * factor }
        let object = try PtychographyArray(rows: s.object.rows, columns: s.object.columns, real: s.object.real.map { $0 * factor },
                                           imaginary: s.object.imaginary.map { $0 * factor })
        let correction = PtychographyPositionCorrection()
        let reference = try SingleslicePtychography.reconstruct(amplitudes: amplitudes, positions: s.positions, object: object, probe: s.probe, iterations: 1,
                                                                fixProbe: true, constrainObjectAmplitude: false, positionCorrection: correction)
        let result = try SingleslicePtychography.reconstructSingle(amplitudes: amplitudes.map { Float($0) }, positions: s.positions, object: object, probe: s.probe,
                                                                   iterations: 1, fixProbe: true, constrainObjectAmplitude: false, positionCorrection: correction, path: path)
        #expect(Self.gap(reference.positions, s.positions) > 0.1)
        #expect(Self.gap(reference.positions, result.positions) < 1e-3)
    }

    /// The fourth powers of the amplitudes would leave the range of Float32 at both ends.
    @Test(arguments: paths, [1e-9, 1e10]) func dimAndBrightAmplitudes(path: ComputePath, brightness: Double) throws {
        let s = try Self.scene().brighter(by: brightness)
        let reference = try Self.run(s, nil, iterations: 1), result = try Self.run(s, path, iterations: 1)
        #expect(Self.gap(reference.positions, s.positions) > 0.1)
        #expect(Self.gap(reference.positions, result.positions) < 1e-3)
    }

    /// The object stays that of a run without a correction until a position has moved.
    @Test(arguments: paths) func aStepOfZeroChangesNothing(path: ComputePath) throws {
        let s = try Self.scene(), sizes = PositionBatches.Sizes(batch: 5, workers: 2)
        let zero = try Self.run(s, path, correction: .init(stepSize: 0), sizes: sizes), without = try Self.run(s, path, correction: nil, sizes: sizes)
        #expect(AmplitudeStreamTests.bits(zero) == AmplitudeStreamTests.bits(without))
    }

    /// The streamed amplitudes are gone over twice in every iteration.
    @Test(arguments: paths) func heldAndStreamed(path: ComputePath) async throws {
        let cube = try AmplitudeStreamTests.cube(), s = try AmplitudeStreamTests.start(), origins = AmplitudeStreamTests.origins
        let array = try await PtychographyPreparation.amplitudes(from: cube, origins: origins).values.map { Float($0) }
        let correction = PtychographyPositionCorrection(stepSize: 0.3, maxUpdateDistance: 0.5, rowSampling: 1, columnSampling: 1, constrainCenterOfMass: true)
        let one = PositionBatches.Sizes(batch: 1, workers: 1)      // on the GPU the bits depend on the size of a batch
        let wanted = try PositionBatches.$fixedSizes.withValue(one) {
            try SingleslicePtychography.reconstructSingle(amplitudes: array, positions: s.positions, object: s.object, probe: s.probe, iterations: 2,
                                                          positionCorrection: correction, path: path)
        }
        #expect(Self.gap(wanted.positions, s.positions) > 0.1)
        for (memoryLimit, tiling) in [(Int.max, ScanTiling.rows(5)), (0, .rows(1)), (0, .rows(2))] {
            let source = AmplitudeStreamTests.CountingSource(cube)
            let stream = try await PtychographyPreparation.amplitudeStream(from: source, origins: origins, tiling: tiling, memoryLimit: memoryLimit)
            let before = await source.tiles
            let result = try await PositionBatches.$fixedSizes.withValue(one) {
                try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: s.positions, object: s.object, probe: s.probe,
                                                                    iterations: 2, positionCorrection: correction, path: path)
            }
            #expect(AmplitudeStreamTests.bits(result) == AmplitudeStreamTests.bits(wanted))
            let passes: Int = stream.isHeld ? 1 : 5, read: [Range<Int>] = await source.tiles
            #expect(read == [[Range<Int>]](repeating: before, count: passes).flatMap { $0 })
        }
    }

    /// Asked before each iteration and before each batch of both passes; a stop at any question comes through.
    @Test(arguments: paths) func cancel(path: ComputePath) throws {
        let s = try Self.scene(), amplitudes = s.amplitudes.map { Float($0) }, asked = Mutex(0)
        func run(stopAt: Int) throws {
            asked.withLock { $0 = 0 }
            let isCancelled: @Sendable () -> Bool = { asked.withLock { (count: inout Int) -> Bool in count += 1; return count == stopAt } }
            try PositionBatches.$fixedSizes.withValue(.init(batch: 12, workers: 2)) {
                _ = try SingleslicePtychography.reconstructSingle(amplitudes: amplitudes, positions: s.positions, object: s.object, probe: s.probe,
                                                                  iterations: 2, positionCorrection: .init(), path: path, isCancelled: isCancelled)
            }
        }
        try run(stopAt: 0)
        #expect(asked.withLock { $0 } == 14)      // two iterations, each asked once and once for each of its three batches in both passes
        for stop in 1...14 {
            #expect(throws: CancellationError.self) { try run(stopAt: stop) }
            #expect(asked.withLock { $0 } == stop)
        }
    }
}

extension MetalSingleTests {
    /// Batches of the correction that end early and take turns in the two sets of buffers.
    @Test(arguments: [Sizes(batch: 1, workers: 1), Sizes(batch: 5, workers: 3), Sizes(batch: 36, workers: 2)])
    func correctionInEveryBatchSize(sizes: PositionBatches.Sizes) throws {
        let s = try PositionCorrectionSingleTests.scene()
        let reference = try PositionCorrectionSingleTests.run(s, nil), result = try PositionCorrectionSingleTests.run(s, .metal, sizes: sizes)
        #expect(PositionCorrectionSingleTests.gap(reference.positions, result.positions) < 1e-3)
        SinglePrecisionTests.expectAgreement(reference, result, errors: 1e-4)
        #expect(AmplitudeStreamTests.bits(result) == AmplitudeStreamTests.bits(try PositionCorrectionSingleTests.run(s, .metal, sizes: sizes)))
    }

    /// Two more complex fields for each position.
    @Test func theCorrectionTakesSmallerBatches() {
        #expect(MetalSingleBatches.batchSize(count: 10_240, pixels: 64 * 64, correcting: true) == 256)
        #expect(MetalSingleBatches.batchSize(count: 46, pixels: 256 * 256, correcting: true) == 46)      // 256 MB are 46 positions
        #expect(MetalSingleBatches.batchSize(count: 47, pixels: 256 * 256, correcting: true) == 24)
    }
}
