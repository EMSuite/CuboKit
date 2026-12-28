import CuboCore
import Foundation
import Testing
@testable import CuboParallax

// The caller's `memoryLimit` for the padded stacks and the upsampled images of parallax (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    private let images = (0..<2).map { b in (0..<64).map { 1 + sin(Double($0 + 5 * b)) } }
    private let none = [ParallaxShift](repeating: .init(row: 0, column: 0), count: 2)

    @Test func upsampledImage() {
        // 16 x 16 points of four Doubles.
        func density(_ limit: Int) throws { _ = try ParallaxSubpixel.kernelDensity(images: images, rows: 8, columns: 8, shifts: none, factor: 2, memoryLimit: limit) }
        #expect(throws: Never.self) { try density(8192) }
        #expect(throws: MemoryCapExceeded(what: "The upsampled parallax image of 16 x 16", bytes: 8192, cap: 8191)) { try density(8191) }
    }

    @Test(arguments: [ParallaxPositionCorrectionVariant.py4DSTEM, .application]) func positionCorrection(variant: ParallaxPositionCorrectionVariant) {
        func correct(_ limit: Int) throws {
            var o = ParallaxPositionCorrectionOptions(iterations: 1)
            o.variant = variant
            _ = try ParallaxSubpixel.correctPositions(images: images, rows: 8, columns: 8, shifts: none, window: [Double](repeating: 1, count: 64),
                                                      scanSampling: .init(row: 1, column: 1), factor: 2, options: o, memoryLimit: limit)
        }
        #expect(throws: Never.self) { try correct(8192) }
        #expect(throws: MemoryCapExceeded.self) { try correct(8191) }
    }

    @Test func paddedStacks() throws {
        let shape = try CubeShape(scanRows: 2, scanColumns: 2, detectorRows: 2, detectorColumns: 2)
        let values = (0..<16).map { Double($0 + 1) }
        for (retention, copies) in [(ParallaxStackRetention.windowed, 1), (.unwindowed, 2)] {
            func prepare(_ limit: Int) throws -> ParallaxPreprocessingResult {
                try ParallaxPreprocessing.prepare(values, shape: shape, reciprocalSampling: .init(row: 0.01, column: 0.01), energyEV: 3e5,
                                                  paddingRows: 2, paddingColumns: 2, detectorMask: [true, true, false, true], retention: retention, memoryLimit: limit)
            }
            let bytes = 4 * 4 * 3 * 8 * copies
            #expect(throws: Never.self) { try prepare(bytes) }
            #expect(throws: ParallaxError.stackTooLarge(bytes: bytes, limit: bytes - 1)) { try prepare(bytes - 1) }
        }
    }

    /// The end-to-end call counts every stack it holds, and the upsampled image beside them, with and without position correction.
    @Test func endToEnd() throws {
        let (setup, e, k) = try DefaultUnchangedTests.endToEndSetup()
        for corrected in [true, false] {
            var options = setup
            if !corrected { options.subpixel?.positionCorrection = nil }
            func run(_ limit: Int?) throws -> ParallaxProcessingResult {
                try ParallaxReconstruction.process(e.cube, shape: CubeShape(e.scan + e.detector),
                    reciprocalSampling: .init(row: k.reciprocalSampling, column: k.reciprocalSampling),
                    scanSampling: .init(row: k.scanSampling, column: k.scanSampling), energyEV: 200000, options: options, memoryLimit: limit)
            }
            let free = try run(nil), image = try #require(free.subpixel)
            let p = free.preprocessing
            let one = p.rows * p.columns * p.detectorIndices.count * 8, upsampled = 32 * image.rows * image.columns
            let stacks = (options.retention == .unwindowed ? 4 : 3) * one
            #expect(try run(stacks + upsampled).subpixel?.image == image.image)
            #expect(throws: MemoryCapExceeded.self) { try run(stacks + upsampled - 1) }
            for limit in [stacks - 1, one, one - 1, 0, .min] { #expect(throws: ParallaxError.self) { try run(limit) } }
            #expect(throws: ParallaxError.stackTooLarge(bytes: stacks, limit: stacks - 1)) { try run(stacks - 1) }
            #expect(throws: Never.self) { try ParallaxReconstruction.reconstruct(p, options: options.reconstruction, memoryLimit: 2 * one) }
            #expect(throws: ParallaxError.stackTooLarge(bytes: 2 * one, limit: 2 * one - 1)) {
                try ParallaxReconstruction.reconstruct(p, options: options.reconstruction, memoryLimit: 2 * one - 1)
            }
        }
    }

    /// Without a limit an upsampled image keeps to what a Mac always gave it: half of the memory.
    @Test func theDefaultIsHalfOfTheMemory() {
        let half = Int(clamping: ProcessInfo.processInfo.physicalMemory / 2)
        let density = #expect(throws: MemoryCapExceeded.self) { try ParallaxSubpixel.kernelDensity(images: images, rows: 8, columns: 8, shifts: none, factor: 0x1p22) }
        #expect(density?.cap == half)
        for variant in [ParallaxPositionCorrectionVariant.py4DSTEM, .application] {
            var o = ParallaxPositionCorrectionOptions(iterations: 1)
            o.variant = variant
            let corrected = #expect(throws: MemoryCapExceeded.self) {
                try ParallaxSubpixel.correctPositions(images: images, rows: 8, columns: 8, shifts: none, window: [Double](repeating: 1, count: 64),
                                                      scanSampling: .init(row: 1, column: 1), factor: 0x1p22, options: o)
            }
            #expect(corrected?.cap == half)
        }
    }
}
