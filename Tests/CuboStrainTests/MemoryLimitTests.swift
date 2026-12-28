import CuboCore
import CuboStrain
import Testing

// The caller's `memoryLimit` for a finely sampled Bragg vector map (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    @Test func braggVectorMap() throws {
        func map(_ limit: Int) throws -> BraggVectorHistogram {
            try StrainMapping.histogram(peaks: [[]], scanRows: 1, scanColumns: 1, detectorRows: 4, detectorColumns: 5, origin: LatticeVector(row: 2, column: 2),
                                        sampling: 2, memoryLimit: limit)
        }
        // 8 x 10 cells of five Doubles.
        #expect(throws: Never.self) { try map(3200) }
        #expect(throws: MemoryCapExceeded(what: "A Bragg vector map of 8 x 10", bytes: 3200, cap: 3199)) { try map(3199) }
    }
}
