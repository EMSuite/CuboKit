import CuboCore
import Foundation
import Testing
@testable import CuboStrain

// Sizes that trapped before (CuboKit#91), one test per public call.

@Suite struct RefusedSizeTests {
    @Test func braggVectorHistogram() {
        for (rows, columns) in [(2, 2), (0, 0), (-1, -3), (Int.max / 2 + 1, 2)] {
            #expect(throws: StrainMappingError.self) {
                _ = try BraggVectorHistogram(rows: rows, columns: columns, values: [1, 2, 3], origin: .init(row: 0, column: 0))
            }
        }
    }

    @Test func rotate() {
        #expect(throws: StrainMappingError.self) {
            _ = try StrainFrame.rotate(exx: [1, 2], eyy: [1], exy: [1, 2], theta: [1, 2], rotation: 0, transposed: false)
        }
    }

    @Test func histogramSampling() {
        for sampling in [1e300, 1e18] {
            #expect(throws: StrainMappingError.self) {
                _ = try StrainMapping.histogram(peaks: [[]], scanRows: 1, scanColumns: 1, detectorRows: 64, detectorColumns: 64,
                                                origin: .init(row: 32, column: 32), sampling: sampling)
            }
        }
    }
}
