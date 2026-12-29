import CuboCore
import Foundation
import Testing

// The caller's `memoryLimit` holds to the byte in every cube edit and in the loading of a cube (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    /// A source that is no `MemoryCube`, so `setScanShape` has to load it.
    private actor Source: StoredCubeSource {
        nonisolated let shape: CubeShape
        nonisolated let elementType: ElementType
        private let inner: MemoryCube
        init(_ inner: MemoryCube) { self.inner = inner; shape = inner.shape; elementType = inner.elementType }
        func readPattern(row: Int, column: Int) async throws -> DiffractionPattern { try await inner.readPattern(row: row, column: column) }
        func readScanTile(rows: Range<Int>) async throws -> ScanTile { try await inner.readScanTile(rows: rows) }
        func readStoredScanTile(rows: Range<Int>) async throws -> StoredScanTile { try await inner.readStoredScanTile(rows: rows) }
    }

    @Test func everyEditKeepsToTheCallersLimit() async throws {
        let shape = try CubeShape(scanRows: 4, scanColumns: 2, detectorRows: 6, detectorColumns: 8)
        let c = Source(try MemoryCube(shape: shape, values: (0..<shape.elementCount).map { Float(($0 * 7) % 23) }))
        let mask = (0..<48).map { $0 == 5 }
        let edits: [(String, (Int) async throws -> EditedCube)] = [
            ("setScanShape", { try await CubeEditing.setScanShape(of: c, rows: 2, columns: 4, memoryLimit: $0) }),
            ("swapScanAndDetector", { try await CubeEditing.swapScanAndDetector(of: c, memoryLimit: $0) }),
            ("swapScanAxes", { try await CubeEditing.swapScanAxes(of: c, memoryLimit: $0) }),
            ("swapDetectorAxes", { try await CubeEditing.swapDetectorAxes(of: c, memoryLimit: $0) }),
            ("binScan", { try await CubeEditing.binScan(of: c, by: 2, memoryLimit: $0) }),
            ("thinScan", { try await CubeEditing.thinScan(of: c, by: 2, memoryLimit: $0) }),
            ("padDetector", { try await CubeEditing.padDetector(of: c, .factor(rows: 2, columns: 2), memoryLimit: $0) }),
            ("resampleDetector", { try await CubeEditing.resampleDetector(of: c, .factor(rows: 2, columns: 2), memoryLimit: $0) }),
            ("medianFilterMaskedPixels", { try await CubeEditing.medianFilterMaskedPixels(of: c, mask: mask, memoryLimit: $0) }),
            ("resampleDetectorFourier", { try await CubeEditing.resampleDetectorFourier(of: c, .scale(2), memoryLimit: $0) }),
        ]
        for (name, edit) in edits {
            let bytes = try await edit(.max).cube.byteCount
            #expect(try await edit(bytes).cube.byteCount == bytes, "\(name)")
            let refusal = await #expect(throws: MemoryCapExceeded.self, "\(name)") { _ = try await edit(bytes - 1) }
            #expect(refusal?.bytes == bytes && refusal?.cap == bytes - 1, "\(name)")
        }
    }

    /// A cube loads in its stored type, and that type's size counts.
    @Test func loadingKeepsToTheCallersLimit() async throws {
        let shape = try CubeShape(scanRows: 3, scanColumns: 2, detectorRows: 4, detectorColumns: 5)
        let stored = Source(try MemoryCube(shape: shape, elementType: .uint16, bytes: [UInt8](repeating: 1, count: 240)))
        let float = Source(try MemoryCube(shape: shape, values: [Float](repeating: 1, count: 120)))
        for (source, bytes) in [(stored, 240), (float, 480)] {
            #expect(try await MemoryCube(loading: source, memoryLimit: bytes).byteCount == bytes)
            await #expect(throws: MemoryCapExceeded(what: "The cube", bytes: bytes, cap: bytes - 1)) {
                _ = try await MemoryCube(loading: source, memoryLimit: bytes - 1)
            }
        }
    }

    /// A cube already in memory is shared under its new shape: nothing is loaded, so nothing is refused.
    @Test func aCubeInMemoryTakesNoMoreForItsNewShape() async throws {
        let shape = try CubeShape(scanRows: 3, scanColumns: 2, detectorRows: 1, detectorColumns: 1)
        let cube = try MemoryCube(shape: shape, values: [1, 2, 3, 4, 5, 6])
        #expect(try await CubeEditing.setScanShape(of: cube, rows: 2, columns: 3, memoryLimit: 0).cube.shape.scanRows == 2)
    }

    /// Without a limit an edit may take what a Mac always gave it: all of the memory.
    @Test func theDefaultIsTheWholeMemory() {
        #expect(CubeEditing.defaultMemoryLimit == Int(clamping: ProcessInfo.processInfo.physicalMemory))
    }

    /// The hot-pixel filter makes a second cube in Float32, whatever type the first is held in.
    @Test func hotPixelFilter() throws {
        let shape = try CubeShape(scanRows: 2, scanColumns: 1, detectorRows: 4, detectorColumns: 4)
        let cube = try MemoryCube(shape: shape, values: (0..<32).map { Float($0 % 5) })
        let free = try HotPixelFilter.filter(cube, threshold: 1)
        #expect(try HotPixelFilter.filter(cube, threshold: 1, memoryLimit: 128).cube.values == free.cube.values)
        #expect(throws: MemoryCapExceeded(what: "The filtered cube", bytes: 128, cap: 127)) { try HotPixelFilter.filter(cube, threshold: 1, memoryLimit: 127) }
    }
}
