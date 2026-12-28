import CuboCore
import Foundation
import Testing
@testable import CuboParallax

// Sizes, shifts and steps that trapped before (CuboKit#91), one test per site.

@Suite struct RefusedSizeTests {
    private let images = (0..<2).map { b in (0..<64).map { 1 + sin(Double($0 + 5 * b)) } }
    private let none = [ParallaxShift](repeating: .init(row: 0, column: 0), count: 2)

    private func density(shifts: [ParallaxShift]? = nil, factor: Double = 2, sigma: Double = 0.125, lanczos: Int? = nil,
                         offsets: ParallaxProbeOffsets? = nil) throws -> ParallaxSubpixelResult {
        try ParallaxSubpixel.kernelDensity(images: images, rows: 8, columns: 8, shifts: shifts ?? none, factor: factor, sigmaPixels: sigma,
                                           lanczosOrder: lanczos, probeOffsets: offsets)
    }

    @Test func upsamplingFactor() {
        #expect(throws: ParallaxError.invalidInput) { _ = try density(factor: 1e300) }
        #expect(throws: MemoryCapExceeded.self) { _ = try density(factor: 1e7) }
    }

    @Test func shifts() {
        for far in [1e300, -1e300, 1e18] {
            #expect(throws: ParallaxError.invalidInput) { _ = try density(shifts: [.init(row: far, column: 0), .init(row: 0, column: 0)]) }
        }
    }

    @Test func probeOffsets() {
        let zeros = [Double](repeating: 0, count: 64)
        for far in [Double.nan, 1e300] {
            #expect(throws: ParallaxError.invalidInput) { _ = try density(offsets: .init(rows: zeros, columns: [Double](repeating: far, count: 64))) }
        }
    }

    @Test func gaussianSigma() { #expect(throws: ParallaxError.invalidInput) { _ = try density(sigma: 1e300) } }

    @Test func lanczosOrder() { #expect(throws: ParallaxError.invalidInput) { _ = try density(lanczos: Int.max) } }

    private func correct(_ variant: ParallaxPositionCorrectionVariant, rows: Int = 8, step: Double) throws -> ParallaxPositionCorrectionResult {
        var o = ParallaxPositionCorrectionOptions(iterations: 1)
        o.variant = variant; o.initialStep = step
        return try ParallaxSubpixel.correctPositions(images: images, rows: rows, columns: 8, shifts: none, window: [Double](repeating: 1, count: 64),
                                                     scanSampling: .init(row: 1, column: 1), factor: 2, options: o)
    }

    @Test func positionCorrectionStep() throws {
        #expect(throws: ParallaxError.self) { _ = try correct(.py4DSTEM, step: 1e300) }
        #expect(try correct(.py4DSTEM, step: 1).scores.count == 2)
    }

    @Test func positionCorrectionStepOfTheApplication() throws {
        #expect(throws: ParallaxError.self) { _ = try correct(.application, step: 1e30) }
        #expect(try correct(.application, step: 1).scores.count == 2)
    }

    @Test func positionCorrectionExtents() { #expect(throws: ParallaxError.invalidInput) { _ = try correct(.py4DSTEM, rows: Int.max / 4, step: 1) } }

    @Test func detectorIndices() {
        for indices in [[[Int.min, 0], [Int.max, 0]], [[0, 0], [0, 1 << 40]]] {
            #expect(throws: ParallaxError.invalidInput) { _ = try ParallaxReconstruction.binSchedule(detectorIndices: indices) }
        }
    }

    @Test func iterationsAtTheSmallestBin() {
        var o = ParallaxReconstructionOptions()
        o.numIterAtMinBin = Int.max
        #expect(throws: ParallaxError.invalidInput) { _ = try ParallaxReconstruction.binSchedule(detectorIndices: [[0, 0], [4, 4]], options: o) }
    }

    @Test func correlationPatch() throws {
        for factor in [Int.max, 1 << 40] {
            #expect(throws: MemoryCapExceeded.self) { _ = try MatrixDFTCorrelation.checkedPatchSize(upsampleFactor: factor, width: 8, height: 8) }
        }
        #expect(try MatrixDFTCorrelation.checkedPatchSize(upsampleFactor: 16, width: 8, height: 8) == 24)
        #expect(try MatrixDFTCorrelation.checkedPatchSize(upsampleFactor: 3, width: 8, height: 8) == 5)
    }
}
