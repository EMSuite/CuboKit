#if canImport(MetalPerformanceShadersGraph)
import CuboCore
import Foundation
import Metal
import MetalPerformanceShadersGraph
import Testing

/// Which lengths Apple's `MPSGraph.fastFourierTransform` takes, how accurate it is and how long it needs, before a ptychography
/// engine is built on it (Apple's documentation states neither). Skipped unless `CUBOKIT_FFT_PROBE` is set:
/// `CUBOKIT_FFT_PROBE=1 swift test -c release --filter GraphFFTProbe`. Prints a line per size, forward and inverse: the largest and the
/// root mean square difference of the first four patterns from the kit's Double transform, relative to the root mean square of the result, for MPSGraph and
/// for the kit's Float32 transform on the CPU; whether two runs give the same bits; the median time of five runs over the batch.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["CUBOKIT_FFT_PROBE"] != nil && !GraphPath.inSimulator, "set CUBOKIT_FFT_PROBE, not in the Simulator"))
struct GraphFFTProbe {
    static let batch = 32

    @Test(arguments: [(64, 64), (128, 128), (192, 192), (256, 256), (512, 512), (32, 48), (165, 165), (132, 132), (13, 26), (127, 127)])
    func accuracyAndTime(rows: Int, columns: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), queue = try #require(device.makeCommandQueue())
        let n = rows * columns, total = Self.batch * n, bytes = total * 2 * MemoryLayout<Float>.stride
        var generator = SystemRandomNumberGenerator()
        // a wave of the size an exit wave has, with noise
        let values = (0..<2 * total).map { k in Float(sin(Double(k % 1009) / 37)) + Float.random(in: -0.2...0.2, using: &generator) }
        let input = try #require(device.makeBuffer(bytes: values, length: bytes, options: .storageModeShared))
        let output = try #require(device.makeBuffer(length: bytes, options: .storageModeShared))
        let shape = [Self.batch, rows, columns].map { NSNumber(value: $0) }

        for inverse in [false, true] {
            let graph = MPSGraph(), descriptor = MPSGraphFFTDescriptor()
            descriptor.inverse = inverse
            descriptor.scalingMode = inverse ? .size : .none
            let source = graph.placeholder(shape: shape, dataType: .complexFloat32, name: nil)
            let result = graph.fastFourierTransform(source, axes: [1, 2], descriptor: descriptor, name: nil)
            let options = MPSGraphCompilationDescriptor()      // as the ptychography engine compiles it
            options.optimizationLevel = .level0
            let executable = graph.compile(with: MPSGraphDevice(mtlDevice: device),
                                           feeds: [source: MPSGraphShapedType(shape: shape, dataType: .complexFloat32)],
                                           targetTensors: [result], targetOperations: nil, compilationDescriptor: options)
            let inputs = [MPSGraphTensorData(input, shape: shape, dataType: .complexFloat32)]
            let results = [MPSGraphTensorData(output, shape: shape, dataType: .complexFloat32)]
            func run() -> [Float] {
                autoreleasepool { _ = executable.run(with: queue, inputs: inputs, results: results, executionDescriptor: nil) }
                return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: 2 * total))
            }
            let first = run()
            var times: [Double] = [], sameBits = true
            for _ in 0..<5 {
                let start = DispatchTime.now().uptimeNanoseconds
                autoreleasepool { _ = executable.run(with: queue, inputs: inputs, results: results, executionDescriptor: nil) }
                times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            }
            if run().map(\.bitPattern) != first.map(\.bitPattern) { sameBits = false }
            times.sort()
            let (graphWorst, graphMean, cpuWorst, cpuMean) = Self.compare(values, first, rows: rows, columns: columns, inverse: inverse)
            print(String(format: "FFTPROBE %dx%d %@ x%d | MPSGraph worst %.2e rms %.2e | vDSP Float worst %.2e rms %.2e | same bits %@ | %.2f ms",
                         rows, columns, inverse ? "inverse" : "forward", Self.batch, graphWorst, graphMean, cpuWorst, cpuMean,
                         sameBits ? "yes" : "no", times[2]))
            fflush(nil)      // the lines so far survive a length that ends the program
            #expect(first.allSatisfy { $0.isFinite }, "\(rows)x\(columns)")
            #expect(graphMean < 1e-5, "\(rows)x\(columns): not a Fourier transform of this length")
        }
    }

    /// The first four patterns of `result` and of the kit's Float32 transform against the kit's Double transform.
    private static func compare(_ values: [Float], _ result: [Float], rows: Int, columns: Int, inverse: Bool)
        -> (graphWorst: Double, graphMean: Double, cpuWorst: Double, cpuMean: Double) {
        let n = rows * columns, double = FFT2D(rows: rows, columns: columns), float = FloatFFT2D(anyRows: rows, columns: columns)
        var power = 0.0, graphWorst = 0.0, graphSum = 0.0, cpuWorst = 0.0, cpuSum = 0.0
        for pattern in 0..<4 {
            let base = 2 * pattern * n
            var re = (0..<n).map { Double(values[base + 2 * $0]) }, im = (0..<n).map { Double(values[base + 2 * $0 + 1]) }
            // the Float transform goes from the natural to the transposed layout, its inverse back
            var aRe = [Float](repeating: 0, count: n), aIm = aRe, bRe = aRe, bIm = aRe
            for r in 0..<rows { for c in 0..<columns {
                let k = r * columns + c, t = inverse ? c * rows + r : k
                aRe[t] = values[base + 2 * k]; aIm[t] = values[base + 2 * k + 1]
            } }
            double.transform(&re, &im, inverse: inverse)
            if inverse { float.inverse(aRe: &aRe, aIm: &aIm, bRe: &bRe, bIm: &bIm) } else { float.forward(aRe: &aRe, aIm: &aIm, bRe: &bRe, bIm: &bIm) }
            for r in 0..<rows { for c in 0..<columns {
                let k = r * columns + c, t = inverse ? k : c * rows + r, scale = inverse ? 1 / Double(n) : 1
                power += re[k] * re[k] + im[k] * im[k]
                let graph = hypot(Double(result[base + 2 * k]) - re[k], Double(result[base + 2 * k + 1]) - im[k])
                let cpu = hypot(Double(bRe[t]) * scale - re[k], Double(bIm[t]) * scale - im[k])
                graphWorst = max(graphWorst, graph); graphSum += graph * graph
                cpuWorst = max(cpuWorst, cpu); cpuSum += cpu * cpu
            } }
        }
        let rms = (power / Double(4 * n)).squareRoot(), count = Double(4 * n)
        return (graphWorst / rms, (graphSum / count).squareRoot() / rms, cpuWorst / rms, (cpuSum / count).squareRoot() / rms)
    }
}
#endif
