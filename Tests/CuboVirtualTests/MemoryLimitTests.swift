import CuboCore
import CuboVirtual
import Foundation
import Testing

// The caller's `memoryLimit` for a cube on the GPU and for a polar cube (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    private let shape = try! CubeShape(scanRows: 2, scanColumns: 3, detectorRows: 8, detectorColumns: 8)   // 384 values, 1536 bytes

    @Test func residentCubeAvailability() {
        let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
        let refused = ResidentCube.availability(of: shape, memoryLimit: 1535)
        #expect(refused == .unavailable(.exceedsMemoryCap(bytes: 1536, cap: 1535, physicalMemory: physical)))
        #expect(ResidentCube.availability(of: shape, elementType: .uint8, memoryLimit: 383)
            == .unavailable(.exceedsMemoryCap(bytes: 384, cap: 383, physicalMemory: physical)))
        for allowed in [ResidentCube.availability(of: shape, memoryLimit: 1536), ResidentCube.availability(of: shape, elementType: .uint8, memoryLimit: 384)] {
            #expect(allowed == (VirtualDiffraction.metalIsAvailable ? .available : .unavailable(.noMetalDevice)))
        }
        #expect(ResidentCube.defaultMemoryLimit == Int(Double(physical) * 0.5))
        #expect(!ResidentCube.fits(shape, memoryLimit: 1535) && ResidentCube.fits(shape, memoryLimit: 1536) == VirtualDiffraction.metalIsAvailable)
    }

    /// With the caller's limit the sentence names the limit, not half of the device's memory.
    @Test func residentCubeMessage() {
        let own = ResidentCube.UnavailableReason.exceedsMemoryCap(bytes: 5_000_000_000, cap: 2_000_000_000, physicalMemory: 8_000_000_000)
        #expect(own.message == "The cube is 5.0 GB in memory; a resident cube may use at most 2.0 GB here.")
        let half = ResidentCube.UnavailableReason.exceedsMemoryCap(bytes: 5_000_000_000, cap: 4_000_000_000, physicalMemory: 8_000_000_000)
        #expect(half.message.contains("half of this device's memory (4.0 GB of 8.0 GB)"))
        for reason in [own, .noMetalDevice, .exceedsMetalBufferLimit(bytes: 2, limit: 1)] { #expect(!reason.message.contains("Mac")) }
    }

    @Test func residentCubeLoading() async throws {
        guard VirtualDiffraction.metalIsAvailable else { return }
        let cube = try MemoryCube(shape: shape, values: [Float](repeating: 1, count: 384))
        #expect(try await ResidentCube(loading: cube, memoryLimit: 1536).byteCount == 1536)
        await #expect(throws: ResidentCubeError.self) { _ = try await ResidentCube(loading: cube, memoryLimit: 1535) }
    }

    /// Without a limit the polar cube keeps to half of the memory; nothing is read before the refusal.
    @Test func polarCubeByDefault() async throws {
        actor Nothing: CubeSource {
            nonisolated let shape: CubeShape
            init(_ shape: CubeShape) { self.shape = shape }
            func readPattern(row: Int, column: Int) async throws -> DiffractionPattern { fatalError("never read") }
            func readScanTile(rows: Range<Int>) async throws -> ScanTile { fatalError("never read") }
        }
        let source = Nothing(try CubeShape(scanRows: 1 << 20, scanColumns: 1 << 20, detectorRows: 8, detectorColumns: 8))
        let polar = try PolarCube(detectorRows: 8, detectorColumns: 8, sampling: PolarSampling(annularCount: 12))
        let refused = await #expect(throws: CuboVirtualError.self) { try await polar.transform(source: source, calibration: Calibration()) }
        let half = String(format: "%.1f GB", Double(ProcessInfo.processInfo.physicalMemory / 2) / 1e9)
        #expect(refused.map { "\($0)" }?.contains("would not fit in \(half)") == true)
    }

    /// The polar cube and the cube in memory count together; a source that is read from elsewhere does not count.
    @Test func polarCube() async throws {
        actor Reader: CubeSource {
            nonisolated let shape: CubeShape
            private let inner: MemoryCube
            init(_ inner: MemoryCube) { self.inner = inner; shape = inner.shape }
            func readPattern(row: Int, column: Int) async throws -> DiffractionPattern { try await inner.readPattern(row: row, column: column) }
            func readScanTile(rows: Range<Int>) async throws -> ScanTile { try await inner.readScanTile(rows: rows) }
        }
        let held = try MemoryCube(shape: shape, values: (0..<384).map { Float($0 % 11) })
        let polar = try PolarCube(detectorRows: 8, detectorColumns: 8, sampling: PolarSampling(annularCount: 12))
        var calibration = Calibration()
        calibration.setOrigin(row: 3.5, column: 3.5)
        let bytes = 6 * polar.annularCount * polar.radialCount * 9
        let reader = Reader(held)
        for (source, need) in [(held as any CubeSource, bytes + 1536), (reader, bytes)] {
            let k = calibration
            func run(_ limit: Int) async throws -> PolarCubeData { try await polar.transform(source: source, calibration: k, memoryLimit: limit) }
            await #expect(throws: Never.self) { _ = try await run(need) }
            for limit in [need - 1, 0, .min] { await #expect(throws: CuboVirtualError.self) { _ = try await run(limit) } }
        }
    }
}
