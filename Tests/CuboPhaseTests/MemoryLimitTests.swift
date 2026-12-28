import CuboCore
import CuboPhase
import Foundation
import Testing

// The caller's `memoryLimit` for the padded grids of DPC and iDPC (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    @Test func paddedGrids() throws {
        let f = try ScanVectorField(scanRows: 6, scanColumns: 5, row: (0..<30).map { sin(Double($0)) }, column: (0..<30).map { cos(Double($0) * 0.7) })
        let k = try IDPCPhysicalCalibration(rowSamplingAngstrom: 1, columnSamplingAngstrom: 1, reciprocalAngstromPerDetectorPixel: 0.01)
        // 12 x 10 points: nine maps of Doubles for DPC, four for iDPC.
        let runs: [(String, Int, (Int) throws -> Void)] = [
            ("The DPC grid of 12 x 10", 8640, { _ = try DPC.reconstruct(f, maxIterations: 1, memoryLimit: $0) }),
            ("The iDPC grid of 12 x 10", 3840, { _ = try IDPC.integrate(f, memoryLimit: $0) }),
            ("The iDPC grid of 12 x 10", 3840, { _ = try IDPC.integratePhysical(f, calibration: k, memoryLimit: $0) }),
        ]
        for (what, bytes, run) in runs {
            #expect(throws: Never.self) { try run(bytes) }
            #expect(throws: MemoryCapExceeded(what: what, bytes: bytes, cap: bytes - 1)) { try run(bytes - 1) }
        }
    }

    /// Without a limit the call keeps to what a Mac always gave it. The refusal names the limit, and comes before anything is taken.
    @Test func theDefaultIsHalfOfTheMemory() throws {
        let f = try ScanVectorField(scanRows: 2, scanColumns: 2, row: [1, 2, 3, 5], column: [2, 1, 4, 3])
        let k = try IDPCPhysicalCalibration(rowSamplingAngstrom: 1, columnSamplingAngstrom: 1, reciprocalAngstromPerDetectorPixel: 0.01)
        let half = Int(clamping: ProcessInfo.processInfo.physicalMemory / 2), wide = IDPCBoundary.zeroPadded(factor: 1 << 22)
        let runs: [() throws -> Void] = [{ _ = try DPC.reconstruct(f, paddingFactor: 0x1p22) }, { _ = try IDPC.integrate(f, boundary: wide) },
                                         { _ = try IDPC.integratePhysical(f, calibration: k, boundary: wide) }]
        for run in runs { #expect(#expect(throws: MemoryCapExceeded.self) { try run() }?.cap == half) }
    }
}
