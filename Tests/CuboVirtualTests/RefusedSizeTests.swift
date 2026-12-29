import CuboCore
import Foundation
import Testing
@testable import CuboVirtual

// Sizes and values that trapped before (CuboKit#91): each now refuses with a typed error, one test per public call.

@Suite struct RefusedSizeTests {
    private let huge = Int.max / 2 + 1       // twice this overflows Int

    private func cube(_ value: (Int) -> Float = { Float(($0 * 7) % 23) }) throws -> MemoryCube {
        let shape = try CubeShape(scanRows: 2, scanColumns: 2, detectorRows: 8, detectorColumns: 8)
        return try MemoryCube(shape: shape, values: (0..<shape.elementCount).map(value))
    }

    @Test func scanImage() throws {
        #expect(throws: CuboVirtualError.sizeMismatch(rows: 2, columns: 2, received: 3)) {
            _ = try ScanImage(scanRows: 2, scanColumns: 2, values: [1, 2, 3], path: .cpu)
        }
        #expect(throws: CuboVirtualError.self) { _ = try ScanImage(scanRows: huge, scanColumns: 2, values: [], path: .cpu) }
        #expect(throws: CuboVirtualError.self) { _ = try ScanImage(scanRows: -1, scanColumns: -1, values: [1], path: .cpu) }
        #expect(try ScanImage(scanRows: 1, scanColumns: 2, values: [1, 2], path: .cpu).values == [1, 2])
    }

    @Test func detectorImage() throws {
        #expect(throws: CuboVirtualError.sizeMismatch(rows: 2, columns: 2, received: 3)) {
            _ = try DetectorImage(detectorRows: 2, detectorColumns: 2, values: [1, 2, 3], path: .cpu)
        }
        #expect(throws: CuboVirtualError.self) { _ = try DetectorImage(detectorRows: huge, detectorColumns: 2, values: [], path: .cpu) }
    }

    @Test func detectorMask() {
        let circle = DetectorGeometry.circle(centerRow: 1, centerColumn: 1, radius: 1)
        #expect(throws: CuboError.self) { _ = try DetectorMask.make(circle, detectorRows: huge, detectorColumns: 2) }
        #expect(throws: MemoryCapExceeded.self) { _ = try DetectorMask.make(circle, detectorRows: 1 << 30, detectorColumns: 1 << 30) }
    }

    @Test func polarCube() {
        #expect(throws: CuboError.self) { _ = try PolarCube(detectorRows: huge, detectorColumns: 2, detectorMask: [true]) }
    }

    @Test func ellipticalRadius() throws {
        #expect(throws: CuboError.self) { _ = try RadialBackground.ellipticalRadius(detectorRows: huge, detectorColumns: 2, origin: (0, 0), ellipse: nil) }
        #expect(throws: CuboError.self) { _ = try RadialBackground.ellipticalRadius(detectorRows: -1, detectorColumns: 2, origin: (0, 0), ellipse: nil) }
        #expect(try RadialBackground.ellipticalRadius(detectorRows: 1, detectorColumns: 3, origin: (0, 0), ellipse: nil) == [0, 1, 2])
    }

    @Test func syntheticProbe() {
        #expect(throws: CuboError.self) { _ = try SyntheticProbe.make(radius: 2, width: 1, detectorRows: huge, detectorColumns: 2) }
    }

    /// Counts near the top of Float32: the window's sums overflow, the centre is NaN and `Int(_:)` of the next window trapped.
    @Test func iteratedWindowSumsThatOverflow() async throws {
        let bright = try cube { $0 < 64 ? 1e38 : Float(($0 * 7) % 23) }
        let map = try await OriginMeasurement.measure(of: bright, radius: 2, estimator: .iteratedWindow())
        #expect(map.row.values[0].isNaN && map.column.values[0].isNaN)
        let plain = try await OriginMeasurement.measure(of: try cube(), radius: 2, estimator: .iteratedWindow())
        #expect(map.row.values[1...] == plain.row.values[1...] && map.column.values[1...] == plain.column.values[1...])
        if VirtualDiffraction.metalIsAvailable {
            let gpu = try await OriginMeasurement.measure(of: bright, radius: 2, estimator: .iteratedWindow(), path: .metal)
            #expect(gpu.row.values[0].isNaN && gpu.column.values[0].isNaN)
        }
    }

    /// Two pixels whose sum overflows while each weighted sum stays finite: 3e38 / inf read as an origin of 0.
    @Test(arguments: [true, false]) func iteratedWindowTotalThatOverflows(binned: Bool) async throws {
        func source(_ value: Float) throws -> MemoryCube {
            var values = [Float](repeating: 0, count: 64)
            values[1] = value; values[8] = value
            return try MemoryCube(shape: CubeShape(scanRows: 1, scanColumns: 1, detectorRows: 8, detectorColumns: 8), values: values)
        }
        for path in VirtualDiffraction.metalIsAvailable ? [ComputePath.cpu, .metal] : [.cpu] {
            let estimator = OriginEstimator.iteratedWindow(binnedCoarse: binned)
            let bright = try await OriginMeasurement.measure(of: source(3e38), radius: 2, estimator: estimator, path: path)
            #expect(bright.row.values[0].isNaN && bright.column.values[0].isNaN, "\(path)")
            let dim = try await OriginMeasurement.measure(of: source(3e28), radius: 2, estimator: estimator, path: path)
            #expect(dim.row.values == [0.5] && dim.column.values == [0.5], "\(path)")
        }
    }

    @Test func probeSizeThresholds() throws {
        let pattern = try DetectorImage(detectorRows: 1, detectorColumns: 2, values: [0, 1], path: .cpu)
        #expect(throws: MemoryCapExceeded.self) { _ = try ProbeSize.estimate(pattern, count: 1 << 42) }
    }

    @Test func gaussianFilter() throws {
        let filter = try GaussianFilter(sigma: 1)
        for (rows, columns) in [(3, 3), (huge, 2), (-1, -2), (0, 0)] {
            #expect(throws: CuboVirtualError.sizeMismatch(rows: rows, columns: columns, received: 2)) {
                _ = try filter.apply([1, 2], rows: rows, columns: columns)
            }
        }
    }

    @Test func iteratedWindowMargin() async throws {
        let c = try cube()
        await #expect(throws: CuboVirtualError.self) {
            _ = try await OriginMeasurement.measure(of: c, radius: 2, estimator: .iteratedWindow(minimumMargin: 1e300))
        }
    }

    @Test func sensitivitySample() {
        #expect(OriginMeasurement.sensitivitySampleIndices(total: 4, limit: Int.max, patternBytes: 0, budgetBytes: 1) == [0, 1, 2, 3])
    }

    @Test func metalExtents() throws {
        let shape = try CubeShape(scanRows: 2, scanColumns: 2, detectorRows: 256, detectorColumns: 256)
        for positions in [1 << 32, Int.max, -1, Int(UInt32.max) / 3 + 1] {
            #expect(throws: CuboVirtualError.self) { _ = try MetalReducers.extents(positions: positions, shape: shape) }
        }
        let wide = try CubeShape(scanRows: 1, scanColumns: 1, detectorRows: 1 << 20, detectorColumns: 1 << 20)
        #expect(throws: CuboVirtualError.self) { _ = try MetalReducers.extents(positions: 1, shape: wide) }
        let e = try MetalReducers.extents(positions: 512, shape: shape)
        #expect(e == (512, 256, 256))
    }

    @Test func prepareMetalAgreesWithTheDevice() async throws {
        if VirtualDiffraction.metalIsAvailable {
            try await VirtualDiffraction.prepareMetal()
        } else {
            await #expect(throws: CuboVirtualError.self) { try await VirtualDiffraction.prepareMetal() }
        }
    }
}
