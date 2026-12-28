import CuboCore
import CuboPtycho
import CuboVirtual
import Foundation
import Testing

/// Timing of single-slice ptychography on detector sizes the vDSP DFT does not take (CuboKit#9). Skipped unless
/// `CUBOKIT_PTYCHO_BENCH` is set: `CUBOKIT_PTYCHO_BENCH=1 swift test -c release --filter PtychoSingleBench`. Prints the
/// median and best of five runs of 2 iterations over 49 positions per size, Double and Float32, after one warm-up;
/// 160 x 160 is the vDSP DFT size beside the Bluestein ones.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["CUBOKIT_PTYCHO_BENCH"] != nil, "set CUBOKIT_PTYCHO_BENCH"))
struct PtychoSingleBench {
    @Test(arguments: [(165, 165), (132, 132), (160, 160)])
    func twoIterations(rows: Int, columns: Int) throws {
        let n = rows * columns, size = 2 * max(rows, columns) + 64, count = 49
        var probeRe = [Double](repeating: 0, count: n)
        for r in 0..<rows { for c in 0..<columns {
            let rr = Double(min(r, rows - r)), cc = Double(min(c, columns - c)); probeRe[r * columns + c] = exp(-(rr * rr + cc * cc) / 400)
        } }
        let probe = try PtychographyArray(rows: rows, columns: columns, real: probeRe, imaginary: [Double](repeating: 0, count: n))
        let object = try PtychographyArray(rows: size, columns: size, real: [Double](repeating: 1, count: size * size),
                                           imaginary: [Double](repeating: 0, count: size * size))
        let positions = (0..<count).map { PtychographyPosition(row: 40 + Double($0 / 7) * 9.3, column: 40 + Double($0 % 7) * 8.7) }
        let amplitudes = (0..<count * n).map { k in 0.5 + 0.4 * sin(Double(k % 977) / 31) }
        func time(_ precision: PtychographyPrecision) throws -> (median: Double, best: Double, result: SingleslicePtychography.Result) {
            var result = try SingleslicePtychography.reconstruct(amplitudes: amplitudes, positions: positions, object: object,
                                                                 probe: probe, iterations: 2, precision: precision)
            var times: [Double] = []
            for _ in 0..<5 {
                let start = DispatchTime.now().uptimeNanoseconds
                result = try SingleslicePtychography.reconstruct(amplitudes: amplitudes, positions: positions, object: object,
                                                                 probe: probe, iterations: 2, precision: precision)
                times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            }
            times.sort()
            return (times[2], times[0], result)
        }
        // timing only: the amplitudes are not a forward model, so the two paths are not compared here
        // (SinglePrecisionNonSquareTests checks the agreement on Bluestein detectors, 165 x 40 among them)
        let double = try time(.double), single = try time(.single)
        print(String(format: "PTYCHOBENCH %dx%d 2 iterations x 49: Double median %.1f ms best %.1f ms | single median %.1f ms best %.1f ms | errors %.4f %.4f",
                     rows, columns, double.median, double.best, single.median, single.best,
                     double.result.errors.last!, single.result.errors.last!))
    }

    /// The Float32 iteration on the CPU and with its transforms on the GPU (CuboKit#130): the best of four single iterations, after one that
    /// compiles the kernels and the transforms' graphs. The graphs are compiled again in every call, so a call of ten iterations is timed too.
    @Test(.enabled(if: VirtualDiffraction.metalIsAvailable, "no Metal device on this machine"),
          arguments: [(64, 2048), (128, 1024), (165, 512), (256, 256), (512, 64)])
    func cpuAgainstMetal(d: Int, count: Int) throws {
        let n = d * d, side = Int(Double(count).squareRoot().rounded(.up)), size = 2 * d + 64
        let amplitudes = (0..<count * n).map { 0.5 + 0.4 * sin(Float($0 % 977) / 31) }
        let probe = try PtychographyArray(rows: d, columns: d, real: (0..<n).map { k in
            let r = Double(min(k / d, d - k / d)), c = Double(min(k % d, d - k % d)); return exp(-(r * r + c * c) / 400)
        }, imaginary: [Double](repeating: 0, count: n))
        let object = try PtychographyArray(rows: size, columns: size, real: [Double](repeating: 1, count: size * size),
                                           imaginary: [Double](repeating: 0, count: size * size))
        let step = Double(d) / Double(side)
        let positions = (0..<count).map { PtychographyPosition(row: Double(d) / 2 + Double($0 / side) * step + 0.3, column: Double(d) / 2 + Double($0 % side) * step) }
        func best(_ path: ComputePath, iterations: Int) throws -> Double {
            var least = Double.infinity
            for run in 0..<5 {
                let start = DispatchTime.now().uptimeNanoseconds
                _ = try SingleslicePtychography.reconstructSingle(amplitudes: amplitudes, positions: positions, object: object, probe: probe,
                                                                  iterations: iterations, path: path)
                if run > 0 { least = min(least, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6) }
            }
            return least
        }
        print(String(format: "PTYCHOMETAL %d x %dx%d, best of 4: one iteration CPU %.1f ms, Metal %.1f ms | ten iterations CPU %.1f ms, Metal %.1f ms",
                     count, d, d, try best(.cpu, iterations: 1), try best(.metal, iterations: 1), try best(.cpu, iterations: 10), try best(.metal, iterations: 10)))
    }

    /// The amplitudes in one Double array, held as Float32, and made again in every iteration (CuboKit#101): the pass that makes them
    /// and one iteration, on a 32 x 32 scan of 128 x 128 patterns in memory. A file adds the time to read it.
    @Test func heldAndStreamedAmplitudes() async throws {
        let scan = 32, d = 128, n = d * d, count = scan * scan
        let values = (0..<count * n).map { Float(5 + 4 * sin(Double($0 % 977) / 31)) }
        let cube = try MemoryCube(shape: CubeShape(scanRows: scan, scanColumns: scan, detectorRows: d, detectorColumns: d), values: values)
        let probe = try PtychographyArray(rows: d, columns: d, real: (0..<n).map { k in
            let r = Double(min(k / d, d - k / d)), c = Double(min(k % d, d - k % d)); return exp(-(r * r + c * c) / 400)
        }, imaginary: [Double](repeating: 0, count: n))
        let size = 2 * d + 64, object = try PtychographyArray(rows: size, columns: size, real: [Double](repeating: 1, count: size * size),
                                                              imaginary: [Double](repeating: 0, count: size * size))
        let positions = (0..<count).map { PtychographyPosition(row: 70 + Double($0 / scan) * 4.3, column: 70 + Double($0 % scan) * 4.7) }
        func best(_ body: () async throws -> Void) async throws -> Double {
            var least = Double.infinity
            for _ in 0..<4 {
                let start = DispatchTime.now().uptimeNanoseconds
                try await body(); least = min(least, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            }
            return least
        }
        for (name, shift) in [("bilinear", PtychographyShift.bilinear), ("spline", .cubicSpline)] {
            let origins = PtychographyOrigins.uniform(row: 64.3, column: 63.6)
            let array = try await best { _ = try await PtychographyPreparation.amplitudes(from: cube, origins: origins, shift: shift) }
            let pass = try await best { _ = try await PtychographyPreparation.amplitudeStream(from: cube, origins: origins, shift: shift, memoryLimit: 0) }
            var iteration = [Double]()
            for memoryLimit in [Int.max, 0] {
                let stream = try await PtychographyPreparation.amplitudeStream(from: cube, origins: origins, shift: shift, memoryLimit: memoryLimit)
                iteration.append(try await best {
                    _ = try await SingleslicePtychography.reconstructSingle(amplitudes: stream, positions: positions, object: object, probe: probe, iterations: 1)
                })
            }
            print(String(format: "PTYCHOSTREAM %@ 1024 x 128x128, best of 4: Double array %.0f ms, Float32 pass %.0f ms | iteration held %.0f ms, streamed %.0f ms",
                         name, array, pass, iteration[0], iteration[1]))
        }
    }
}
