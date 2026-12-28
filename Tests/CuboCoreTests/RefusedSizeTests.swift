import Foundation
import Testing
@testable import CuboCore

// Sizes and lengths that do not fit, one test per public call that trapped on them before (CuboKit#91): each now refuses.

@Suite struct RefusedSizeTests {
    private let huge = Int.max / 2 + 1       // twice this overflows Int

    private func cube() throws -> MemoryCube {
        let shape = try CubeShape(scanRows: 2, scanColumns: 2, detectorRows: 5, detectorColumns: 6)
        return try MemoryCube(shape: shape, values: (0..<shape.elementCount).map { Float(($0 * 7) % 23) })
    }

    @Test func diffractionPattern() {
        #expect(throws: CuboError.self) { _ = try DiffractionPattern(detectorRows: huge, detectorColumns: 2, values: []) }
        #expect(throws: CuboError.self) { _ = try DiffractionPattern(detectorRows: -2, detectorColumns: -2, values: [1, 2, 3, 4]) }
    }

    @Test func calibratedAxes() {
        let c = Calibration()
        #expect(c.scanRowAxis(count: -1).isEmpty && c.scanColumnAxis(count: -1).isEmpty)
        #expect(c.detectorRowAxis(count: -1).isEmpty && c.detectorColumnAxis(count: -1).isEmpty)
        #expect(c.scanRowAxis(count: 2).count == 2)
    }

    @Test func scanField() {
        #expect(throws: (any Error).self) { _ = try ScanField(scanRows: huge, scanColumns: 2, values: []) }
    }

    @Test func cropMap() {
        #expect(FrameTransform.cropMap([1, 2, 3, 4], mapWidth: huge, mapHeight: 2, columnOffset: 0, rowOffset: 0, width: 1, height: 1) == nil)
        #expect(FrameTransform.cropMap([1, 2, 3, 4], mapWidth: 2, mapHeight: 2, columnOffset: Int.max, rowOffset: 0, width: 1, height: 1) == nil)
        #expect(FrameTransform.cropMap([1, 2, 3, 4], mapWidth: 2, mapHeight: 2, columnOffset: 1, rowOffset: 1, width: 1, height: 1) == [4])
    }

    @Test func originFit() {
        #expect(throws: OriginFitError.self) { _ = try OriginFit.fit([1, 2], rows: huge, columns: 2, model: .plane) }
    }

    @Test func npyWriteExtents() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("cubokit-\(UUID().uuidString).npy")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: CuboError.self) { try NPYFile.write([], shape: [huge, 2], to: url) }
        #expect(throws: CuboError.self) { try NPYFile.write([1, 2, 3, 4], shape: [-2, -2], to: url) }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func npyWriteHeaderLongerThanItsLengthField() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("cubokit-\(UUID().uuidString).npy")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: CuboError.self) { try NPYFile.write([1], shape: [Int](repeating: 1, count: 40_000), to: url) }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func hotPixelReplacer() throws {
        var mask = [Bool](repeating: false, count: 12)
        mask[5] = true
        let replacer = try HotPixelFilter.Replacer(rows: 3, columns: 4, mask: mask)
        var short = [Float](repeating: 1, count: 11)
        #expect(throws: HotPixelFilterError.self) { try replacer.apply(to: &short) }
        #expect(short == [Float](repeating: 1, count: 11))
        var frame = [Float](repeating: 1, count: 12)
        for base in [1, -1, Int.max] { #expect(throws: HotPixelFilterError.self) { try replacer.apply(to: &frame, base: base) } }
        frame[5] = 9
        try replacer.apply(to: &frame)
        #expect(frame[5] == 1)
    }

    @Test func viewOfPattern() throws {
        let geometry = try CubeViewGeometry(source: try cube().shape, specification: CubeViewSpecification(detectorBin: 1))
        #expect(throws: CuboError.self) { _ = try geometry.viewOfPattern([1, 2, 3]) }
        #expect(try geometry.viewOfPattern([Float](repeating: 2, count: 30)).count == 30)
    }

    @Test func padDetectorExtents() async throws {
        let source = try cube()
        for spec in [CubeEditing.PadSpecification.factor(rows: 1e300, columns: 1), .factor(rows: 1, columns: 1e17), .outputSize(rows: Int.max, columns: Int.max)] {
            await #expect(throws: (any Error).self, "\(spec)") { _ = try await CubeEditing.padDetector(of: source, spec) }
        }
    }

    @Test func resampleDetectorExtents() async throws {
        let source = try cube()
        for spec in [CubeEditing.ResampleSpecification.factor(rows: 1e300, columns: 1), .factor(rows: 1, columns: 1e17), .outputSize(rows: Int.max, columns: Int.max)] {
            await #expect(throws: (any Error).self, "\(spec)") { _ = try await CubeEditing.resampleDetector(of: source, spec) }
        }
    }

    @Test func scanShape() async throws {
        let source = try cube()
        await #expect(throws: CuboError.self) { _ = try await CubeEditing.setScanShape(of: source, rows: huge, columns: 2) }
    }

    @Test func checkedArithmetic() throws {
        #expect(checkedProduct(3, 4) == 12 && checkedProduct(huge, 2) == nil && checkedProduct(-1, -1) == nil)
        #expect(checkedInt(1e19) == nil && checkedInt(.nan) == nil && checkedInt(.infinity) == nil && checkedInt(-3) == -3)
        #expect(throws: MemoryCapExceeded.self) { _ = try checkedMapCount("a map", rows: 100, columns: 100, elementBytes: 8, cap: 79_999) }
        #expect(try checkedMapCount("a map", rows: 100, columns: 100, elementBytes: 8, cap: 80_000) == 10_000)
    }
}
