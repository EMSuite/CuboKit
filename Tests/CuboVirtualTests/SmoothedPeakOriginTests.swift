//
//  SmoothedPeakOriginTests.swift
//  The iterated-window origin started at the maximum of the Gaussian-filtered pattern, as py4DSTEM's get_origin starts (#134).
//  The planted patterns: a beam of radius 4.5 px, four Bragg disks of the same size 17 px away and four at 24.5 px. The block
//  start (the default, kept as it was) is shown on a Bragg disk.
//

import Foundation
import Testing
import CuboCore
import CuboVirtual

@Suite struct SmoothedPeakOriginTests {
    /// One pattern per beam centre: the beam 95 counts high, the nearer Bragg disks `bragg` times that, the farther ones 0.6
    /// times the nearer, on a background of 1.
    static func cube(beams: [(row: Double, column: Double)], bragg: Double, rows: Int = 64, columns: Int = 64) throws -> MemoryCube {
        func disk(_ i: Int, _ j: Int, _ row: Double, _ column: Double) -> Double {
            let d = ((Double(i) - row) * (Double(i) - row) + (Double(j) - column) * (Double(j) - column)).squareRoot()
            return 1 / (1 + exp(3.2 * (d - 4.5)))
        }
        var values = [Float]()
        values.reserveCapacity(beams.count * rows * columns)
        for beam in beams {
            var disks = [(height: 95.0, row: beam.row, column: beam.column)]
            for k in 0..<4 {
                let a = Double.pi / 4 + Double(k) * Double.pi / 2, b = Double(k) * Double.pi / 2
                disks.append((95 * bragg, beam.row + 17 * sin(a), beam.column + 17 * cos(a)))
                disks.append((57 * bragg, beam.row + 24.5 * sin(b), beam.column + 24.5 * cos(b)))
            }
            for i in 0..<rows { for j in 0..<columns {
                var v = 1.0
                for d in disks { v += d.height * disk(i, j, d.row, d.column) }
                values.append(Float(v))
            } }
        }
        return try MemoryCube(shape: try CubeShape([1, beams.count, rows, columns]), values: values)
    }

    /// The beam centred on, and half a pixel beside, every pixel of a 9 × 9 square: every way it can lie on a grid of 8 px blocks.
    static let beams: [(row: Double, column: Double)] = {
        var out: [(row: Double, column: Double)] = []
        for r in 0..<18 { for c in 0..<18 {
            out.append((row: 28 + 0.5 * Double(r), column: 28 + 0.5 * Double(c)))
        } }
        return out
    }()

    static func distances(_ map: OriginMap, _ beams: [(row: Double, column: Double)]) -> [Double] {
        beams.indices.map { k in
            let dr = map.row.values[k] - beams[k].row, dc = map.column.values[k] - beams[k].column
            return (dr * dr + dc * dc).squareRoot()
        }
    }

    /// Radii as `ProbeSize` reads them on such maximum patterns (7.5 px, the Bragg disks counted in) and twice the beam's own.
    @Test(arguments: [(0.58, 7.5), (0.58, 9.0), (0.8, 7.5), (0.8, 9.0)])
    func theBeamWinsWhereverItLies(bragg: Double, radius: Double) async throws {
        let cube = try Self.cube(beams: Self.beams, bragg: bragg)
        let peak = try await OriginMeasurement.measure(of: cube, radius: radius, estimator: .iteratedWindow(seed: .smoothedPeak))
        let block = try await OriginMeasurement.measure(of: cube, radius: radius, estimator: .iteratedWindow())
        let python = try await OriginMeasurement.measure(of: cube, radius: radius, estimator: .py4DSTEM)
        let worst = Self.distances(peak, Self.beams).max() ?? .infinity
        #expect(worst < 0.05, "worst origin \(worst) px from the beam")
        #expect((Self.distances(python, Self.beams).max() ?? .infinity) < 0.05, "py4DSTEM finds the same beams")
        let lost = Self.distances(block, Self.beams).count { $0 > 10 }
        #expect(lost > 0, "the block start loses the beam on this fixture (\(lost) of \(Self.beams.count))")
    }

    /// Without passes the origin is the start: the maximum of scipy's `gaussian_filter(sigma=radius)` (reflecting edges, cut at 4
    /// sigma), here summed directly, in Double, on patterns of noise with one bright pixel near an edge.
    @Test(arguments: [1.0, 2.5, 3.0]) func theStartIsTheGaussianMaximum(radius: Double) async throws {
        let rows = 18, columns = 25
        var counts = LowDoseOriginTests.Counts(state: 134)
        for corner in [(1, 2), (16, 22), (9, 0)] {
            var pattern = (0..<rows * columns).map { _ in counts.poisson(4) }
            pattern[corner.0 * columns + corner.1] = 60
            let reach = Int(4 * radius + 0.5)
            func mirrored(_ i: Int, _ n: Int) -> Int {
                var k = i
                while k < 0 || k >= n { k = k < 0 ? -k - 1 : 2 * n - 1 - k }
                return k
            }
            func filtered(_ r: Int, _ c: Int) -> Double {
                var sum = 0.0
                for dr in -reach...reach { for dc in -reach...reach {
                    let w = exp(-Double(dr * dr + dc * dc) / (2 * radius * radius))
                    sum += w * Double(pattern[mirrored(r + dr, rows) * columns + mirrored(c + dc, columns)])
                } }
                return sum
            }
            let all = (0..<rows * columns).map { filtered($0 / columns, $0 % columns) }
            let best = try #require(all.indices.max { all[$0] < all[$1] })
            let cube = try MemoryCube(shape: try CubeShape([1, 1, rows, columns]), values: pattern)
            let map = try await OriginMeasurement.measure(of: cube, radius: radius,
                                                          estimator: .iteratedWindow(passes: 0, seed: .smoothedPeak))
            #expect(map.row.values[0] == Double(best / columns) && map.column.values[0] == Double(best % columns))
        }
    }

    /// Rows and columns are not mixed up, and a detector that is no multiple of the block (radius 12: blocks of 3 px) has cut blocks at its edge.
    @Test func aDetectorThatIsNotSquare() async throws {
        let beams = [(row: 14.0, column: 60.0), (row: 33.5, column: 20.25)]
        let cube = try Self.cube(beams: beams, bragg: 0.3, rows: 47, columns: 80)
        for radius in [4.5, 12.0] {
            let map = try await OriginMeasurement.measure(of: cube, radius: radius, radiusScale: 6 / radius,
                                                          estimator: .iteratedWindow(minimumMargin: 0, seed: .smoothedPeak))
            let worst = Self.distances(map, beams).max() ?? .infinity
            #expect(worst < 0.1, "radius \(radius): \(worst) px")
        }
    }

    /// The low-dose cubes of `LowDoseOriginTests`. Measured plane error in px, this start / the block start / py4DSTEM's one pass:
    /// peak 3 on 0.5: 0.10 / 0.11 / 1.15; 1 on 0.2: 1.31 / 1.55 / 6.19; 2 on 1: 0.51 / 1.99 / 5.31; 1 on 0.5: 3.57 / 5.67 / 2.98.
    /// `brightestDisk` is steadier there (0.10, 0.19, 0.23, 1.11), but loses the beam more often beside strong Bragg disks.
    @Test(arguments: [(3.0, 0.5, UInt64(11), 0.15), (1.0, 0.2, UInt64(12), 1.5), (2.0, 1.0, UInt64(14), 0.7),
                      (1.0, 0.5, UInt64(13), 4)])
    func theStartHoldsAtLowDose(peak: Double, background: Double, seed: UInt64, bound: Double) async throws {
        let (cube, truth) = try LowDoseOriginTests.cube(peak: peak, background: background, seed: seed)
        let map = try await OriginMeasurement.measure(of: cube, radius: 3, estimator: .iteratedWindow(seed: .smoothedPeak))
        let block = try await OriginMeasurement.measure(of: cube, radius: 3, estimator: .iteratedWindow())
        let e = LowDoseOriginTests.errors(map, truth), b = LowDoseOriginTests.errors(block, truth)
        #expect(e.plane < bound, "plane error \(e.plane) px (block start \(b.plane))")
        #expect(e.median < 0.7, "median error \(e.median) px")
        #expect(e.plane <= b.plane + 0.02, "no worse than the block start: \(e.plane) vs \(b.plane)")
    }

    /// A dead pixel in the beam is filled as the passes fill it, and an all-dead pattern gives the detector's middle.
    @Test func missingPixelsAreFilled() async throws {
        let beam = [(row: 32.0, column: 32.0)]
        var values = try await Self.cube(beams: beam, bragg: 0.58).readPattern(row: 0, column: 0).values
        for k in [32 * 64 + 32, 30 * 64 + 34, 5] { values[k] = k == 5 ? .infinity : .nan }
        let shape = try CubeShape([1, 2, 64, 64])
        let cube = try MemoryCube(shape: shape, values: values + [Float](repeating: .nan, count: 64 * 64))
        let map = try await OriginMeasurement.measure(of: cube, radius: 7.5, estimator: .iteratedWindow(seed: .smoothedPeak))
        #expect(Self.distances(map, beam + beam)[0] < 0.05)
        #expect(map.row.values[1].isFinite && map.column.values[1].isFinite)
    }

    /// From a point to a radius far wider than the detector: a finite centre at a bounded cost.
    @Test(arguments: [1e-6, 0.3, 40, 1e3, 8e5]) func everyRadiusGivesACentre(radius: Double) async throws {
        let cube = try Self.cube(beams: [(32, 32)], bragg: 0.5)
        let map = try await OriginMeasurement.measure(of: cube, radius: radius, estimator: .iteratedWindow(seed: .smoothedPeak))
        let r = map.row.values[0], c = map.column.values[0]
        #expect((0...63).contains(r) && (0...63).contains(c), "radius \(radius): \(r), \(c)")
    }

    @Test func theStartIsRefusedOnMetal() async throws {
        let cube = try Self.cube(beams: [(32, 32)], bragg: 0.5)
        await #expect(throws: CuboVirtualError.unsupportedOnMetal("The smoothed-peak seed of the iterated-window origin")) {
            _ = try await OriginMeasurement.measure(of: cube, radius: 7.5, estimator: .iteratedWindow(seed: .smoothedPeak), path: .metal)
        }
    }

    /// The window's sensitivity is read with the start it is asked for: on the beam a wide window takes in the four Bragg disks around
    /// it evenly; from the block start it sits on one of them and the wide window drags it.
    @Test func theSensitivityUsesTheSameStart() async throws {
        let cube = try Self.cube(beams: [(32, 32)], bragg: 0.58)
        let peak = try #require(try await OriginMeasurement.windowSensitivity(of: cube, radius: 7.5, seed: .smoothedPeak))
        let block = try #require(try await OriginMeasurement.windowSensitivity(of: cube, radius: 7.5))
        #expect(peak < 0.2 && block > 1, "\(peak) and \(block) px")
    }
}
