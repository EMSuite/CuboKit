import CuboCore
import CuboVirtual
import Foundation
import Testing
@testable import CuboBragg

// Sizes and options that trapped before (CuboKit#91), one test per public call; and the lattice mask's cancel and progress (#93).

@Suite struct RefusedSizeTests {
    private let huge = Int.max / 2 + 1       // twice this overflows Int

    @Test func braggVectors() throws {
        #expect(throws: CuboBraggError.self) { _ = try BraggVectors(scanRows: 2, scanColumns: 2, peaks: [[]]) }
        #expect(throws: CuboBraggError.self) { _ = try BraggVectors(scanRows: huge, scanColumns: 2, peaks: []) }
        #expect(try BraggVectors(scanRows: 1, scanColumns: 1, peaks: [[]]).peaks.count == 1)
    }

    @Test func originMeasurement() {
        let guess = BraggDetectorCenter(row: 1, column: 1)
        #expect(throws: CuboBraggError.self) {
            _ = try BraggOriginMeasurement(scanRows: 1, scanColumns: 2, row: [1, 2], column: [1], found: [true, true], guess: guess, score: .distance)
        }
        #expect(throws: CuboBraggError.self) {
            _ = try BraggOriginMeasurement(scanRows: huge, scanColumns: 2, row: [], column: [], found: [], guess: guess, score: .distance)
        }
    }

    @Test func fillNonFinite() {
        var d: [Double] = [1, .nan, 3], f: [Float] = [1, .nan, 3]
        for (rows, columns) in [(2, 2), (huge, 2), (-1, -3)] {
            #expect(throws: CuboBraggError.self) { try BraggDetector.fillNonFinite(&d, rows: rows, columns: columns) }
            #expect(throws: CuboBraggError.self) { try BraggDetector.fillNonFinite(&f, rows: rows, columns: columns) }
        }
        #expect(d[1].isNaN && f[1].isNaN, "a refused image is left as it was")
    }

    @Test func rawHistogram() throws {
        let v = try BraggVectors(scanRows: 1, scanColumns: 1, peaks: [[BraggPeak(row: 1, column: 1, intensity: 2)]])
        for (rows, columns) in [(0, 4), (-3, -3), (huge, 2)] {
            #expect(throws: CuboError.self) { _ = try BraggOrigin.rawHistogram(v, rows: rows, columns: columns) }
        }
        #expect(throws: MemoryCapExceeded.self) { _ = try BraggOrigin.rawHistogram(v, rows: 1 << 30, columns: 1 << 30) }
        #expect(try BraggOrigin.rawHistogram(v, rows: 3, columns: 3)[4] == 2)
    }

    @Test func latticeMask() {
        for (rows, columns) in [(0, 4), (-3, -3), (huge, 2)] {
            #expect(throws: CuboError.self) {
                _ = try BraggMasking.latticeMask(detectorRows: rows, detectorColumns: columns, g1: (4, 0), g2: (0, 4), radius: 1, origin: (8, 8), maximumDistance: 8)
            }
        }
    }

    @Test func braggMask() throws {
        let v = try BraggVectors(scanRows: 1, scanColumns: 1, peaks: [[]])
        #expect(throws: CuboError.self) {
            _ = try BraggMasking.mask(vectors: v, scanRow: 0, scanColumn: 0, detectorRows: huge, detectorColumns: 2, radius: 1)
        }
    }

    @Test func upsampleFactor() {
        for factor in [Int.max, 1 << 40] {
            var o = BraggDiskOptions()
            o.upsampleFactor = factor
            #expect(throws: CuboBraggError.self) { try o.validate() }
        }
    }

    @Test func latticeMaskReportsAndStops() throws {
        func mask(_ progress: ((Double) -> Void)?, _ cancel: (() -> Bool)?) throws -> [Int] {
            try BraggMasking.latticeMask(detectorRows: 16, detectorColumns: 16, g1: (4, 0), g2: (0, 4), radius: 1, origin: (8, 8), maximumDistance: 8,
                                         progress: progress, isCancelled: cancel)
        }
        var seen: [Double] = [], asked = 0
        let a = try mask({ seen.append($0) }, { asked += 1; return false })
        #expect(seen.last == 1 && seen.count > 2 && zip(seen, seen.dropFirst()).allSatisfy { $0 < $1 })
        #expect(asked == 49, "the 7 x 7 lattice points, each once (\(asked))")
        #expect(try mask(nil, nil) == a)
        asked = 0
        #expect(throws: CancellationError.self) { _ = try mask(nil, { asked += 1; return asked == 3 }) }
        #expect(asked == 3)
    }
}
