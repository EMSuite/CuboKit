@testable import CuboPtycho
import Foundation
import Synchronization
import Testing

/// The positions are transformed on every core and added up in scan order (CuboKit#94): the result must not depend on the batch
/// size or the number of cores. One position at a time on one worker is the plain loop over the positions.
@Suite struct PositionBatchesTests {
    typealias Sizes = PositionBatches.Sizes
    static let sizes = [Sizes(batch: 2, workers: 2), Sizes(batch: 5, workers: 3), Sizes(batch: 7, workers: 16), Sizes(batch: 100, workers: 4), nil]

    /// Detectors that take every path of the transforms: 12 x 18 and 13 x 15 go through Bluestein, and their
    /// pixel counts leave a gap between the buffers of two positions; 16 x 48 runs on vDSP's DFT, its buffers without a gap.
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

    @Test(arguments: [PtychographyPrecision.double, .single], detectors)
    func thePositionCorrectionDoesNotDependOnTheBatches(precision: PtychographyPrecision, detector: (Int, Int)) throws {
        let correction = PtychographyPositionCorrection(stepSize: 0.4, constrainCenterOfMass: true)
        let loop = try Self.run(detector, precision, correction, Sizes(batch: 1, workers: 1))
        for sizes in Self.sizes { #expect(try Self.run(detector, precision, correction, sizes) == loop) }
        #expect(try loop != Self.run(detector, precision, nil, Sizes(batch: 1, workers: 1)))     // it moves the positions
    }

    /// Three states, or three slices.
    @Test(arguments: detectors)
    func severalLayersDoNotDependOnTheBatches(detector: (Int, Int)) throws {
        let s = try Self.scene(detector), probes = try MixedstatePtychography.initialProbes(from: s.probe, count: 3, seed: 5)
        let slices = try PtychographyStack((0..<3).map { k in      // three different slices
            try PtychographyArray(rows: s.object.rows, columns: s.object.columns, real: s.object.real.map { $0 - 0.03 * Double(k) },
                                  imaginary: s.object.imaginary.map { $0 + 0.02 * Double(k) })
        })
        func run(_ sizes: Sizes?) throws -> [UInt64] {
            try PositionBatches.$fixedSizes.withValue(sizes) {
                let mixed = try MixedstatePtychography.reconstruct(amplitudes: s.amplitudes, positions: s.positions, object: s.object, probes: probes,
                                                                   iterations: 2, normalizationMinimum: 0.7)
                let multi = try MultislicePtychography.reconstruct(amplitudes: s.amplitudes, positions: s.positions, object: slices, probe: s.probe,
                                                                   sliceThicknesses: [20, 35], wavelength: 0.02, rowSampling: 0.4, columnSampling: 0.5,
                                                                   iterations: 2, normalizationMinimum: 0.7)
                let values: [[Double]] = [mixed.object.real, mixed.object.imaginary, mixed.probes.real, mixed.probes.imaginary, mixed.errors,
                                          multi.object.real, multi.object.imaginary, multi.probe.real, multi.probe.imaginary, multi.errors]
                return values.flatMap { $0.map(\.bitPattern) }
            }
        }
        let loop = try run(Sizes(batch: 1, workers: 1))
        for sizes in Self.sizes { #expect(try run(sizes) == loop) }
    }

    /// The terms reach every sum in the order of a loop over the positions, the layers and the pixels, written out here. Their sizes differ
    /// by many orders, so another order, or a subtotal, ends in other bits.
    @Test(arguments: [(planes: 1, probes: 3), (planes: 3, probes: 1)])
    func theLayersAddUpAsALoopDoes(planes: Int, probes: Int) throws {
        let layers = 3, rows = 4, columns = 6, n = 24, objectRows = 7, objectColumns = 9, plane = 63, count = 11
        @Sendable func term(_ position: Int, _ grid: Int, _ k: Int) -> Double {
            let v: Int = (position * 7919 + grid * 104_729 + k * 31) % 9973, power: Double = pow(10, Double(v % 13 - 6))
            return (Double(v) - 5000.1) * power
        }
        @Sendable func centre(_ position: Int) -> (row: Int, column: Int) { (position * 3 % 8 - 1, position * 5 % 11) }
        // the loop: grids 0 to 2 of a layer are its object terms, then two per probe, the object intensity and the error
        var object = [[Double]](repeating: [Double](repeating: 0, count: planes * plane), count: 3), error = 0.0
        var probe = [[Double]](repeating: [Double](repeating: 0, count: probes * n), count: 2), intensity = [Double](repeating: 0, count: n)
        for p in 0..<count {
            for layer in 0..<layers { for k in 0..<n {
                let r = k / columns, c = k % columns, at = centre(p)
                let row = (at.row + (r < 2 ? r : r - rows) + objectRows) % objectRows
                let column = (at.column + (c < 3 ? c : c - columns) + objectColumns) % objectColumns
                let j = (planes == 1 ? 0 : layer * plane) + row * objectColumns + column
                for g in 0..<3 { object[g][j] += term(p, 3 * layer + g, k) }
            } }
            for q in 0..<probes { for k in 0..<n { for g in 0..<2 { probe[g][q * n + k] += term(p, 100 + 2 * q + g, k) } } }
            for k in 0..<n { intensity[k] += term(p, 200, k); error += term(p, 201, k) }
        }
        for sizes in [Sizes(batch: 1, workers: 1)] + Self.sizes {
            let sums = PositionBatches.$fixedSizes.withValue(sizes) {
                LayeredSums(positions: count, layers: layers, planes: planes, probes: probes, rows: rows, columns: columns,
                            objectRows: objectRows, objectColumns: objectColumns, scratch: true)
            }
            defer { sums.free() }
            for _ in 0..<2 {      // a second iteration starts from zero
                let total = try sums.iterate(object: ([0], [0]), check: {}) { position, slot, at, _, _ in
                    sums.patches.set(slot: slot, row: centre(position).row, column: centre(position).column)
                    for k in 0..<n {
                        for layer in 0..<layers {
                            at.objectRe(layer)[k] = term(position, 3 * layer, k); at.objectIm(layer)[k] = term(position, 3 * layer + 1, k)
                            at.weight(layer)[k] = term(position, 3 * layer + 2, k)
                        }
                        for q in 0..<probes { at.probeRe(q)[k] = term(position, 100 + 2 * q, k); at.probeIm(q)[k] = term(position, 101 + 2 * q, k) }
                        at.objectIntensity[k] = term(position, 200, k); at.error[k] = term(position, 201, k)
                    }
                }
                #expect(total == error)
                #expect([sums.objectRe.doubles, sums.objectIm.doubles, sums.weight.doubles] == object)
                #expect([sums.probeRe.doubles, sums.probeIm.doubles] == probe && sums.objectIntensity.doubles == intensity)
            }
        }
    }

    /// The bytes a batch is planned with are the bytes it takes, here with a slot and a scratch for each of four workers.
    @Test func theBatchOfLayersFollowsTheMemory() {
        let sums = PositionBatches.$fixedSizes.withValue(Sizes(batch: 4, workers: 4)) {
            LayeredSums(positions: 9, layers: 4, planes: 4, probes: 1, rows: 16, columns: 16, objectRows: 16, objectColumns: 16, scratch: true)
        }
        defer { sums.free() }
        #expect(sums.batchBytes == 4 * LayeredSums.bytesPerPosition(layers: 4, probes: 1, count: 256))
        let large = LayeredSums.bytesPerPosition(layers: 4, probes: 1, count: 512 * 512)
        #expect(large == 20 * 512 * 512 * 8 && PositionBatches.maxBytes / large == 6)
    }

    /// Every position once, in its own slot, and a worker never runs two at a time; the parts see the batches in order.
    @Test func everyPositionIsVisitedOnce() throws {
        for (count, batch, workers) in [(1, 4, 4), (10, 3, 2), (64, 16, 8), (17, 100, 5)] {
            let batches = PositionBatches.$fixedSizes.withValue(Sizes(batch: batch, workers: workers)) {
                PositionBatches(count: count, bytesPerPosition: 1)
            }
            let visits = Mutex([Int](repeating: 0, count: count)), busy = Mutex(Set<Int>()), added = Mutex([Range<Int>]())
            try batches.run(check: {}, transform: { position, slot, worker in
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
