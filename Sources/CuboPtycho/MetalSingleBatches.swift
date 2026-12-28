//
//  MetalSingleBatches.swift
//  The transforms of the Float32 single-slice engine on the GPU. A batch of positions goes through one command buffer:
//
//    ramp      the probe's spectrum times the phase ramp of the position's fraction of a pixel
//    inverse   the shifted probe
//    exit      times the object patch
//    forward   the far field
//    project   the measured amplitude in place of the far field's, minus the far field; the residual of every row
//    inverse   the difference wave
//
//  The transforms are MPSGraph's, the rest kernels compiled from the source below in Metal's safe math mode. The CPU adds a finished
//  batch to the sums, in scan order as the CPU engine does, while the GPU works on the next one: adding on the GPU would need atomic
//  operations, whose order, and with it the last digits, changes from run to run.
//

#if canImport(MetalPerformanceShadersGraph)
import CuboCore
import CuboVirtual
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// The device, its queue and the three kernels, made on first use. Immutable, and Metal's objects are thread-safe, which is what the
/// unchecked conformance states.
private final class MetalPtychography: @unchecked Sendable {
    let device: any MTLDevice, queue: any MTLCommandQueue
    let ramp: any MTLComputePipelineState, exit: any MTLComputePipelineState, project: any MTLComputePipelineState

    static let shared: Result<MetalPtychography, CuboVirtualError> = {
        guard let device = MTLCreateSystemDefaultDevice() else { return .failure(.noMetalDevice) }
        guard MPSSupportsMTLDevice(device) else { return .failure(.metal("the device does not run Metal Performance Shaders")) }
        do { return .success(try MetalPtychography(device: device)) } catch let error as CuboVirtualError {
            return .failure(error)
        } catch { return .failure(.metal(error.localizedDescription)) }
    }()

    private init(device: any MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw CuboVirtualError.metal("no command queue") }
        self.queue = queue
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try device.makeLibrary(source: Self.source, options: options)
        func pipeline(_ name: String) throws -> any MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw CuboVirtualError.metal("no function \(name)") }
            return try device.makeComputePipelineState(function: function)
        }
        ramp = try pipeline("cubo_ptycho_ramp"); exit = try pipeline("cubo_ptycho_exit"); project = try pipeline("cubo_ptycho_project")
    }

    /// Mirrors `struct CuboPtychoShape` in the source.
    struct Shape {
        let rows: UInt32, columns: UInt32, objectRows: UInt32, objectColumns: UInt32
    }

    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct CuboPtychoShape { uint rows; uint columns; uint objectRows; uint objectColumns; };

    inline float2 cubo_multiply(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

    // One thread per pixel: x the column, y the row, z the slot. A slot's ramps are its rows' phase factors, then its columns'.
    kernel void cubo_ptycho_ramp(const device float2 *spectrum [[buffer(0)]],
                                 const device float2 *ramps [[buffer(1)]],
                                 device float2 *wave [[buffer(2)]],
                                 constant CuboPtychoShape &s [[buffer(3)]],
                                 uint3 id [[thread_position_in_grid]])
    {
        const ulong n = (ulong)s.rows * s.columns, k = (ulong)id.y * s.columns + id.x;
        const device float2 *ramp = ramps + (ulong)id.z * ((ulong)s.rows + s.columns);
        wave[(ulong)id.z * n + k] = cubo_multiply(spectrum[k], cubo_multiply(ramp[id.y], ramp[(ulong)s.rows + id.x]));
    }

    // One thread per pixel. The patch is centred on the slot's object pixel (row, column), which lies inside the object, and wraps.
    kernel void cubo_ptycho_exit(const device float2 *shifted [[buffer(0)]],
                                 const device float2 *object [[buffer(1)]],
                                 const device int2 *centres [[buffer(2)]],
                                 device float2 *wave [[buffer(3)]],
                                 constant CuboPtychoShape &s [[buffer(4)]],
                                 uint3 id [[thread_position_in_grid]])
    {
        const int rows = s.rows, columns = s.columns, objectRows = s.objectRows, objectColumns = s.objectColumns;
        const int2 centre = centres[id.z];
        const int r = id.y, c = id.x;
        int row = centre.x + (r < (rows + 1) / 2 ? r : r - rows);
        int column = centre.y + (c < (columns + 1) / 2 ? c : c - columns);
        if (row < 0) { row += objectRows; } else if (row >= objectRows) { row -= objectRows; }
        if (column < 0) { column += objectColumns; } else if (column >= objectColumns) { column -= objectColumns; }
        const ulong k = ((ulong)id.z * s.rows + id.y) * s.columns + id.x;
        wave[k] = cubo_multiply(shifted[k], object[(ulong)row * s.objectColumns + column]);
    }

    // One thread per row of a slot (x the row, y the slot): measured F / |F| - F, a vanishing F taking phase 0, and the row's residual.
    kernel void cubo_ptycho_project(const device float2 *farField [[buffer(0)]],
                                    const device float *measured [[buffer(1)]],
                                    device float2 *wave [[buffer(2)]],
                                    device float *residuals [[buffer(3)]],
                                    constant CuboPtychoShape &s [[buffer(4)]],
                                    uint2 id [[thread_position_in_grid]])
    {
        const ulong row = (ulong)id.y * s.rows + id.x, first = row * s.columns;
        float residual = 0.0f;
        for (uint c = 0; c < s.columns; ++c) {
            const float2 f = farField[first + c];
            const float wanted = measured[first + c];
            const float magnitude = sqrt(f.x * f.x + f.y * f.y);
            const float miss = wanted - magnitude;
            residual += miss * miss;
            if (magnitude > 0.0f) {
                const float scale = wanted / magnitude;
                wave[first + c] = float2(scale * f.x - f.x, scale * f.y - f.y);
            } else {
                wave[first + c] = float2(wanted, 0.0f);
            }
        }
        residuals[row] = residual;
    }
    """
}

final class MetalSingleBatches: SingleBatches {
    private let context: MetalPtychography, shape: MetalPtychography.Shape
    private let positions: [PtychographyPosition], rows: Int, columns: Int, n: Int
    private let size: Int, workers: Int, parts: (object: Int, probe: Int)
    private let forward: MPSGraphExecutable, inverse: MPSGraphExecutable
    private let object: any MTLBuffer, spectrum: any MTLBuffer
    private let rowFrequency: [Double], columnFrequency: [Double]
    /// Two sets of buffers: the CPU adds up one batch while the GPU works on the other.
    private let sets: [Buffers]

    /// The buffers of one batch.
    private final class Buffers {
        let ramps: any MTLBuffer, centres: any MTLBuffer, measured: any MTLBuffer, residuals: any MTLBuffer
        /// The waves a kernel writes and a transform reads; the shifted probes; the far fields and then the difference waves.
        let wave: any MTLBuffer, shifted: any MTLBuffer, result: any MTLBuffer
        let waveData: MPSGraphTensorData, shiftedData: MPSGraphTensorData, resultData: MPSGraphTensorData
        let patches: PatchIndices

        init(_ device: any MTLDevice, size: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int) throws {
            let n = rows * columns, float = MemoryLayout<Float>.stride
            ramps = try buffer(device, 2 * float * size * (rows + columns)); centres = try buffer(device, 2 * float * size)
            measured = try buffer(device, float * size * n); residuals = try buffer(device, float * size * rows)
            wave = try buffer(device, 2 * float * size * n); shifted = try buffer(device, 2 * float * size * n)
            result = try buffer(device, 2 * float * size * n)
            let shape = [size, rows, columns].map { NSNumber(value: $0) }
            waveData = MPSGraphTensorData(wave, shape: shape, dataType: .complexFloat32)
            shiftedData = MPSGraphTensorData(shifted, shape: shape, dataType: .complexFloat32)
            resultData = MPSGraphTensorData(result, shape: shape, dataType: .complexFloat32)
            patches = PatchIndices(slots: size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        }
        deinit { patches.free() }
    }

    /// Positions per batch: at most 256, and the two sets of buffers at most ``PositionBatches/maxBytes`` unless one position needs more.
    static func batchSize(count: Int, pixels n: Int) -> Int {
        if let fixed = PositionBatches.fixedSizes { return min(fixed.batch, count) }
        return max(1, min(count, 256, PositionBatches.maxBytes / (2 * 28 * n)))      // three complex fields and the measured amplitudes
    }

    init(positions: [PtychographyPosition], rows: Int, columns: Int, objectRows: Int, objectColumns: Int) throws {
        context = try MetalPtychography.shared.get()
        guard let shapeRows = UInt32(exactly: rows), let shapeColumns = UInt32(exactly: columns), objectRows <= Int(Int32.max) / 2,
              objectColumns <= Int(Int32.max) / 2 else { throw PtychographyError.invalidInput }
        shape = .init(rows: shapeRows, columns: shapeColumns, objectRows: UInt32(objectRows), objectColumns: UInt32(objectColumns))
        self.positions = positions; self.rows = rows; self.columns = columns; n = rows * columns
        let size = Self.batchSize(count: positions.count, pixels: rows * columns), device = context.device
        self.size = size
        workers = PositionBatches.fixedSizes?.workers ?? max(ProcessInfo.processInfo.activeProcessorCount, 1)
        parts = (min(objectRows, workers), min(rows, workers))
        object = try buffer(device, 2 * MemoryLayout<Float>.stride * objectRows * objectColumns)
        spectrum = try buffer(device, 2 * MemoryLayout<Float>.stride * rows * columns)
        sets = try (0..<2).map { _ in
            try Buffers(device, size: size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        }
        rowFrequency = (0..<rows).map { frequency($0, rows) }; columnFrequency = (0..<columns).map { frequency($0, columns) }
        let extents = [size, rows, columns].map { NSNumber(value: $0) }
        func transform(inverse: Bool) -> MPSGraphExecutable {
            let graph = MPSGraph(), descriptor = MPSGraphFFTDescriptor()
            descriptor.inverse = inverse
            descriptor.scalingMode = inverse ? .size : .none
            let input = graph.placeholder(shape: extents, dataType: .complexFloat32, name: nil)
            let output = graph.fastFourierTransform(input, axes: [1, 2], descriptor: descriptor, name: nil)
            return graph.compile(with: MPSGraphDevice(mtlDevice: device),
                                 feeds: [input: MPSGraphShapedType(shape: extents, dataType: .complexFloat32)],
                                 targetTensors: [output], targetOperations: nil, compilationDescriptor: nil)
        }
        forward = transform(inverse: false); inverse = transform(inverse: true)
    }

    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double]) {
        let o = floats(object), s = floats(spectrum)
        for j in 0..<re.count { o[2 * j] = re.pointer[j]; o[2 * j + 1] = im.pointer[j] }
        for k in 0..<n { s[2 * k] = Float(real[k]); s[2 * k + 1] = Float(imaginary[k]) }
    }

    func add(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
             to sums: UpdateSums<Float>, errors: OwnedBuffer<Float>, check: () throws -> Void) throws {
        typealias Work = (positions: Range<Int>, set: Buffers, commands: MPSCommandBuffer)
        var running: Work?
        defer { running?.commands.waitUntilCompleted() }      // an error leaves no batch behind that still writes
        func finish(_ work: Work) throws {
            work.commands.waitUntilCompleted()
            if let error = work.commands.error { throw CuboVirtualError.metal(error.localizedDescription) }
            guard work.commands.status == .completed else {
                throw CuboVirtualError.metal("command buffer status \(work.commands.status.rawValue)")
            }
            collect(work.positions, work.set, object: object, sums, errors)
        }
        var first = range.lowerBound, turn = 0
        while first < range.upperBound {
            try check()
            let batch = first..<min(first + size, range.upperBound), set = sets[turn % 2]      // its last batch is added up already
            try autoreleasepool {
                fill(set, batch, amplitudes + (first - range.lowerBound) * n)
                let commands = MPSCommandBuffer(from: context.queue)
                try encode(set, commands)
                commands.commit()
                let previous = running
                running = (batch, set, commands)
                if let previous { try finish(previous) }
            }
            first = batch.upperBound; turn += 1
        }
        if let last = running { try finish(last) }
    }

    /// The inputs of a batch. The slots past its end keep what they hold; their results are not read.
    private func fill(_ set: Buffers, _ batch: Range<Int>, _ amplitudes: UnsafePointer<Float>) {
        floats(set.measured).update(from: amplitudes, count: batch.count * n)
        let ramps = floats(set.ramps), centres = set.centres.contents().assumingMemoryBound(to: Int32.self), patches = set.patches
        for (slot, position) in batch.enumerated() {
            let centre = nearestPixel(positions[position]), ramp = ramps + 2 * slot * (rows + columns)
            for r in 0..<rows {
                let phase = -2 * Double.pi * rowFrequency[r] * centre.rowFraction
                ramp[2 * r] = Float(cos(phase)); ramp[2 * r + 1] = Float(sin(phase))
            }
            for c in 0..<columns {
                let phase = -2 * Double.pi * columnFrequency[c] * centre.columnFraction
                ramp[2 * (rows + c)] = Float(cos(phase)); ramp[2 * (rows + c) + 1] = Float(sin(phase))
            }
            patches.set(slot: slot, row: centre.row, column: centre.column)
            // the first probe pixel lies on the patch's centre
            centres[2 * slot] = Int32(patches.rowPointer(slot: slot)[0]); centres[2 * slot + 1] = Int32(patches.columnPointer(slot: slot)[0])
        }
    }

    private func encode(_ set: Buffers, _ commands: MPSCommandBuffer) throws {
        let pixels = MTLSize(width: columns, height: rows, depth: size), lines = MTLSize(width: rows, height: size, depth: 1)
        try dispatch(commands, context.ramp, [spectrum, set.ramps, set.wave], pixels)
        _ = inverse.encode(to: commands, inputs: [set.waveData], results: [set.shiftedData], executionDescriptor: nil)
        try dispatch(commands, context.exit, [set.shifted, object, set.centres, set.wave], pixels)
        _ = forward.encode(to: commands, inputs: [set.waveData], results: [set.resultData], executionDescriptor: nil)
        try dispatch(commands, context.project, [set.result, set.measured, set.wave, set.residuals], lines)
        _ = inverse.encode(to: commands, inputs: [set.waveData], results: [set.resultData], executionDescriptor: nil)
    }

    /// One kernel over `threads`, its buffers in order and the shape after them.
    private func dispatch(_ commands: MPSCommandBuffer, _ pipeline: any MTLComputePipelineState, _ buffers: [any MTLBuffer],
                          _ threads: MTLSize) throws {
        guard let encoder = commands.makeComputeCommandEncoder() else { throw CuboVirtualError.metal("no command encoder") }
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        var constants = shape
        encoder.setBytes(&constants, length: MemoryLayout<MetalPtychography.Shape>.stride, index: buffers.count)
        let width = max(1, pipeline.threadExecutionWidth)
        encoder.dispatchThreads(threads, threadsPerThreadgroup: MTLSize(width: width, height: max(1, pipeline.maxTotalThreadsPerThreadgroup / width),
                                                                        depth: 1))
        encoder.endEncoding()
    }

    /// Adds a finished batch to the sums, on every core, the positions in scan order.
    private func collect(_ batch: Range<Int>, _ set: Buffers, object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
                         _ sums: UpdateSums<Float>, _ errors: OwnedBuffer<Float>) {
        let residuals = floats(set.residuals)
        for (slot, position) in batch.enumerated() {
            errors.pointer[position] = Float((0..<rows).reduce(0.0) { $0 + Double(residuals[slot * rows + $1]) })
        }
        func field(_ buffer: any MTLBuffer) -> SlotFields<Float> {
            let first = UnsafePointer(floats(buffer))
            return SlotFields(re: first, im: first + 1, stride: 2 * n, step: 2)
        }
        let shifted = field(set.shifted), difference = field(set.result), patches = set.patches, parts = parts, count = batch.count
        DispatchQueue.concurrentPerform(iterations: parts.object + parts.probe) { part in
            sums.add(slots: count, part: part, of: parts, patches: patches, object: object, shifted: shifted, difference: difference)
        }
    }
}

private func buffer(_ device: any MTLDevice, _ bytes: Int) throws -> any MTLBuffer {
    guard bytes <= device.maxBufferLength, let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
        throw CuboVirtualError.metal("no buffer of \(bytes) bytes")
    }
    return buffer
}

private func floats(_ buffer: any MTLBuffer) -> UnsafeMutablePointer<Float> { buffer.contents().assumingMemoryBound(to: Float.self) }
#endif
