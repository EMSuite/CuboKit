import CuboPtycho
import Foundation
import Synchronization
import Testing

/// The positions are transformed on every core and added up in scan order (CuboKit#94): the result must not depend on the batch
/// size or the number of cores. One position at a time on one worker is the plain loop over the positions.
@Suite struct PositionBatchesTests {
    typealias Sizes = PositionBatches.Sizes
    static let sizes = [Sizes(batch: 2, workers: 2), Sizes(batch: 5, workers: 3), Sizes(batch: 7, workers: 16), Sizes(batch: 100, workers: 4), nil]

    /// Detectors that take every path of the transforms: 12 x 18 and 13 x 15 go through Bluestein in at least one direction, the
    /// second with an odd number of pixels, so that the buffers of two positions are not neighbours; 16 x 48 runs on vDSP's DFT.
    static let detectors = [(12, 18), (13, 15), (16, 48)]

    /// 23 positions at fractions of a pixel on a 31 x 50 object, whose patches overlap and wrap around.
    static func scene(_ detector: (Int, Int)) throws -> (amplitudes: [Double], positions: [PtychographyPosition], object: PtychographyArray, probe: PtychographyArray) {
        let (rows, columns) = detector, objectRows = 31, objectColumns = 50, count = 23
        func field(_ rows: Int, _ columns: Int, _ value: (Double, Double) -> (Double, Double)) throws -> PtychographyArray {
            let v = (0..<rows * columns).map { value(Double($0 / columns), Double($0 % columns)) }
            return try PtychographyArray(rows: rows, columns: columns, real: v.map(\.0), imaginary: v.map(\.1))
        }
        let probe = try field(rows, columns) { r, c in
            let y = min(r, Double(rows) - r), x = min(c, Double(columns) - c), g = 0.2 * exp(-(y * y + x * x) / 14)
            return (g, 0.1 * y * g)
        }
        let object = try field(objectRows, objectColumns) { r, c in
            let p = 0.4 * sin(r / 5) * cos(c / 7); return (0.9 * cos(p), 0.9 * sin(p))
        }
        let positions = (0..<count).map { PtychographyPosition(row: Double($0 / 5) * 6.37 - 1.2, column: Double($0 % 5) * 8.21 + 0.4) }
        let amplitudes = (0..<count * rows * columns).map { 0.3 + 0.25 * sin(Double($0 % 311) / 17) }
        return (amplitudes, positions, object, probe)
    }

    static func run(_ detector: (Int, Int), _ precision: PtychographyPrecision, _ correction: PtychographyPositionCorrection?, _ sizes: Sizes?) throws -> [UInt64] {
        let s = try scene(detector)
        let r = try PositionBatches.$fixedSizes.withValue(sizes) {
            try SingleslicePtychography.reconstruct(amplitudes: s.amplitudes, positions: s.positions, object: s.object, probe: s.probe,
                                                    iterations: 3, normalizationMinimum: 0.7, fixProbeCenterOfMass: true,
                                                    positionCorrection: correction, precision: precision)
        }
        let values: [[Double]] = [r.object.real, r.object.imaginary, r.probe.real, r.probe.imaginary, r.errors,
                                  r.positions.map(\.row), r.positions.map(\.column)]
        return values.flatMap { $0.map(\.bitPattern) }
    }

    @Test(arguments: [PtychographyPrecision.double, .single], detectors)
    func theResultDoesNotDependOnTheBatches(precision: PtychographyPrecision, detector: (Int, Int)) throws {
        let loop = try Self.run(detector, precision, nil, Sizes(batch: 1, workers: 1))
        for sizes in Self.sizes { #expect(try Self.run(detector, precision, nil, sizes) == loop) }
    }

    @Test(arguments: detectors)
    func thePositionCorrectionDoesNotDependOnTheBatches(detector: (Int, Int)) throws {
        let correction = PtychographyPositionCorrection(stepSize: 0.4, constrainCenterOfMass: true)
        let loop = try Self.run(detector, .double, correction, Sizes(batch: 1, workers: 1))
        for sizes in Self.sizes { #expect(try Self.run(detector, .double, correction, sizes) == loop) }
        #expect(try loop != Self.run(detector, .double, nil, Sizes(batch: 1, workers: 1)))     // it moves the positions
    }

    /// Every position once, in its own slot, and a worker never runs two at a time; the parts see the batches in order.
    @Test func everyPositionIsVisitedOnce() throws {
        for (count, batch, workers) in [(1, 4, 4), (10, 3, 2), (64, 16, 8), (17, 100, 5)] {
            let batches = PositionBatches.$fixedSizes.withValue(Sizes(batch: batch, workers: workers)) {
                PositionBatches(count: count, bytesPerPosition: 1)
            }
            let visits = Mutex([Int](repeating: 0, count: count)), busy = Mutex(Set<Int>()), added = Mutex([Range<Int>]())
            try batches.run(isCancelled: nil, transform: { position, slot, worker in
                #expect(slot < batches.size && worker < batches.workers)
                #expect(busy.withLock { $0.insert(worker).inserted })
                visits.withLock { $0[position] += 1 }
                _ = busy.withLock { $0.remove(worker) }
            }, parts: 1, add: { positions, _ in added.withLock { $0.append(positions) } })
            #expect(visits.withLock { $0 } == [Int](repeating: 1, count: count))
            #expect(added.withLock { $0.flatMap(Array.init) } == Array(0..<count))
        }
    }

    /// A batch holds at most four positions per core and fewer when their buffers would pass the byte limit.
    @Test func theBatchFollowsTheMemory() {
        let cores = ProcessInfo.processInfo.activeProcessorCount
        #expect(PositionBatches(count: 10_000, bytesPerPosition: 1).size == 4 * cores)
        #expect(PositionBatches(count: 3, bytesPerPosition: 1).size == 3)
        let small = PositionBatches(count: 10_000, bytesPerPosition: 100, maxBytes: 250)
        #expect(small.size == min(2, 4 * cores) && small.workers <= small.size)
        #expect(PositionBatches(count: 10_000, bytesPerPosition: 100, maxBytes: 10).size == 1)
    }
}
