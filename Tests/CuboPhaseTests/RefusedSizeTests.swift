import CuboCore
import Foundation
import Testing
@testable import CuboPhase

// Sizes that trapped before (CuboKit#91), one test per public call; and DPC's cancel and progress (#93).

@Suite struct RefusedSizeTests {
    private func field(_ n: Int = 6) throws -> ScanVectorField {
        try ScanVectorField(scanRows: n, scanColumns: n, row: (0..<(n * n)).map { sin(Double($0)) }, column: (0..<(n * n)).map { cos(Double($0) * 0.7) })
    }

    @Test func scanVectorField() {
        #expect(throws: CuboPhaseError.self) { _ = try ScanVectorField(scanRows: Int.max / 2 + 1, scanColumns: 2, row: [], column: []) }
    }

    @Test func dpcPadding() throws {
        let f = try field()
        #expect(throws: CuboPhaseError.self) { _ = try DPC.reconstruct(f, paddingFactor: 1e300) }
        #expect(throws: MemoryCapExceeded.self) { _ = try DPC.reconstruct(f, paddingFactor: 1e6) }
    }

    @Test func idpcPadding() throws {
        let f = try field()
        #expect(throws: MemoryCapExceeded.self) { _ = try IDPC.integrate(f, boundary: .zeroPadded(factor: 1_000_000)) }
    }

    @Test func dpcReportsAndStops() throws {
        let f = try field()
        var seen: [Int] = [], asked = 0
        let a = try DPC.reconstruct(f, maxIterations: 12, isCancelled: { asked += 1; return false }, progress: { done, total in
            #expect(total == 12); seen.append(done)
        })
        #expect(seen == Array(1...a.accepted.count) && asked == a.accepted.count)
        #expect(try DPC.reconstruct(f, maxIterations: 12) == a)
        asked = 0; seen = []
        #expect(throws: CancellationError.self) {
            _ = try DPC.reconstruct(f, maxIterations: Int.max, stoppingCriterion: 0, backtrack: false, isCancelled: { asked += 1; return asked == 3 },
                                    progress: { done, _ in seen.append(done) })
        }
        #expect(seen == [1, 2])
    }
}
