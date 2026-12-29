import CuboParallax
import Foundation
import Testing

/// Timing of the steps after the parallax alignment on made images (CuboKit#94): the upsampled image, the position correction in both
/// variants and the depth sections. Skipped unless `CUBOKIT_SUBPIXEL_BENCH` is set:
/// `CUBOKIT_SUBPIXEL_BENCH=1 swift test -c release --filter SubpixelBench`. Prints the time and a hash of the result's bits.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["CUBOKIT_SUBPIXEL_BENCH"] != nil, "set CUBOKIT_SUBPIXEL_BENCH"))
struct SubpixelBench {
    static let rows = 150, columns = 170, count = 120
    static let images: [[Double]] = (0..<count).map { (b: Int) -> [Double] in
        (0..<rows * columns).map { (k: Int) -> Double in
            let r = Double(k / columns), c = Double(k % columns), noise = Double((k * 7919 + b * 104_729) % 1009) / 1009
            return 1 + 0.1 * sin(r / 5 + Double(b) / 40) * cos(c / 7) + 0.05 * noise
        }
    }
    static let shifts = (0..<count).map { (b: Int) -> ParallaxShift in ParallaxShift(row: 1.7 * sin(Double(b)), column: 2.1 * cos(Double(2 * b))) }
    static let window = [Double](repeating: 1, count: rows * columns)

    private func timed(_ name: String, _ body: () throws -> [Double]) rethrows {
        let start = DispatchTime.now().uptimeNanoseconds
        let values = try body()
        let time = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let hash = values.reduce(UInt64(14_695_981_039_346_656_037)) { ($0 ^ $1.bitPattern) &* 1_099_511_628_211 }
        print("SUBPIXEL \(name): \(String(format: "%.0f", time)) ms, bits \(String(hash, radix: 16))")
    }

    @Test func times() throws {
        let images = Self.images, rows = Self.rows, columns = Self.columns
        for order in [nil, 3] {
            try timed("upsampled image\(order == nil ? "" : ", Lanczos 3")") {
                try ParallaxSubpixel.kernelDensity(images: images, rows: rows, columns: columns, shifts: Self.shifts, factor: 2, lanczosOrder: order).image
            }
        }
        for variant in [ParallaxPositionCorrectionVariant.py4DSTEM, .application] {
            try timed("position correction, 2 iterations, \(variant)") {
                var options = ParallaxPositionCorrectionOptions(iterations: 2)
                options.variant = variant
                let result = try ParallaxSubpixel.correctPositions(images: images, rows: rows, columns: columns, shifts: Self.shifts, window: Self.window,
                    scanSampling: .init(row: 1, column: 1), factor: 2, options: options)
                return result.offsets.rows + result.offsets.columns + result.scores + result.image.image
            }
        }
        try timed("depth sections, 3 planes") {
            try ParallaxDepthSectioning.section(stack: images, rows: rows, columns: columns, probeAngles: Self.shifts.map { .init(row: $0.row / 100, column: $0.column / 100) },
                sampling: .init(row: 1, column: 1), wavelength: 0.025, ctf: .defocusOnly(c1Angstrom: 80), depthsAngstrom: [-50, 0, 120]).flatMap { $0 }
        }
    }
}
