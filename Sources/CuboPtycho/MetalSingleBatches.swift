//
//  MetalSingleBatches.swift
//  The transforms of the Float32 single-slice engine on the GPU. A batch of positions goes through one
//  `MPSCommandBuffer`:
//
//    ramp      the probe's spectrum times the phase ramp of the position's fraction of a pixel
//    inverse   the shifted probe
//    exit      times the object patch
//    forward   the far field
//    project   the measured amplitude in place of the far field's, minus the far field; the residual of every row
//    inverse   the difference wave
//
//  The position correction is a second pass, whose batches go through
//
//    ramp, inverse, exit, forward      the far field again
//    change, forward (twice)           minus the far field of the updated object read one row, then one column further
//    normal                            five sums over every row of the detector, which the CPU adds up in Double
//
//  The transforms are MPSGraph's, the rest kernels compiled from the source below in Metal's safe math mode with its
//  precise functions. The CPU adds a finished batch to the sums, in scan order as the CPU engine does, while the GPU works on the next
//  one: adding the positions in parallel on the GPU would need atomic operations, whose order, and with it the last digits, changes from run to run.
//

#if canImport(MetalPerformanceShadersGraph)
import CuboCore
import CuboVirtual
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// The device, its queue and the kernels, made on first use. Immutable, and Metal's objects are thread-safe, which is what the
/// unchecked conformance states.
private final class MetalPtychography: @unchecked Sendable {
    let device: any MTLDevice, queue: any MTLCommandQueue
    let ramp: any MTLComputePipelineState, exit: any MTLComputePipelineState, project: any MTLComputePipelineState
    let change: any MTLComputePipelineState, normal: any MTLComputePipelineState

    static let shared: Result<MetalPtychography, CuboVirtualError> = {
        #if targetEnvironment(simulator)
        // There is a device, but MPSGraph throws an Objective-C exception on its first buffer, which ends the app (iOS 27.2).
        return .failure(.metal("the Simulator does not run Metal Performance Shaders Graph"))
        #else
        guard let device = MTLCreateSystemDefaultDevice() else { return .failure(.noMetalDevice) }
        guard MPSSupportsMTLDevice(device) else { return .failure(.metal("the device does not run Metal Performance Shaders")) }
        do { return .success(try MetalPtychography(device: device)) } catch let error as CuboVirtualError {
            return .failure(error)
        } catch { return .failure(.metal(error.localizedDescription)) }
        #endif
    }()

    private init(device: any MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw CuboVirtualError.metal("no command queue") }
        self.queue = queue
        let options = MTLCompileOptions()
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        let library = try device.makeLibrary(source: Self.source, options: options)
        func pipeline(_ name: String) throws -> any MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw CuboVirtualError.metal("no function \(name)") }
            return try device.makeComputePipelineState(function: function)
        }
        ramp = try pipeline("cubo_ptycho_ramp"); exit = try pipeline("cubo_ptycho_exit"); project = try pipeline("cubo_ptycho_project")
        change = try pipeline("cubo_ptycho_change"); normal = try pipeline("cubo_ptycho_normal")
    }

    /// Mirrors `struct CuboPtychoShape` in the source.
    struct Shape {
        let rows: UInt32, columns: UInt32, objectRows: UInt32, objectColumns: UInt32
        /// For `change`: how much further the updated object is read. For `normal`: the factor of the intensities.
        var rowStep: UInt32 = 0, columnStep: UInt32 = 0, scale: Float = 1
    }

    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct CuboPtychoShape { uint rows; uint columns; uint objectRows; uint objectColumns; uint rowStep; uint columnStep; float scale; };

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

    // The object pixel under the probe pixel (r, c) of a patch centred on `centre`, which lies inside the object; the patch wraps.
    inline ulong cubo_object_pixel(int2 centre, int r, int c, constant CuboPtychoShape &s)
    {
        const int rows = s.rows, columns = s.columns, objectRows = s.objectRows, objectColumns = s.objectColumns;
        int row = centre.x + (r < (rows + 1) / 2 ? r : r - rows);
        int column = centre.y + (c < (columns + 1) / 2 ? c : c - columns);
        if (row < 0) { row += objectRows; } else if (row >= objectRows) { row -= objectRows; }
        if (column < 0) { column += objectColumns; } else if (column >= objectColumns) { column -= objectColumns; }
        return (ulong)row * s.objectColumns + column;
    }

    // One thread per pixel.
    kernel void cubo_ptycho_exit(const device float2 *shifted [[buffer(0)]],
                                 const device float2 *object [[buffer(1)]],
                                 const device int2 *centres [[buffer(2)]],
                                 device float2 *wave [[buffer(3)]],
                                 constant CuboPtychoShape &s [[buffer(4)]],
                                 uint3 id [[thread_position_in_grid]])
    {
        const ulong k = ((ulong)id.z * s.rows + id.y) * s.columns + id.x;
        wave[k] = cubo_multiply(shifted[k], object[cubo_object_pixel(centres[id.z], id.y, id.x, s)]);
    }

    // One thread per pixel: the shifted probe times the object's change when `after` is read a step further than `before`. The step is
    // one row or column, so the pixel is still less than two objects away from the first.
    kernel void cubo_ptycho_change(const device float2 *shifted [[buffer(0)]],
                                   const device float2 *before [[buffer(1)]],
                                   const device float2 *after [[buffer(2)]],
                                   const device int2 *centres [[buffer(3)]],
                                   device float2 *wave [[buffer(4)]],
                                   constant CuboPtychoShape &s [[buffer(5)]],
                                   uint3 id [[thread_position_in_grid]])
    {
        const ulong k = ((ulong)id.z * s.rows + id.y) * s.columns + id.x;
        const int2 centre = centres[id.z], further = centre + int2(s.rowStep, s.columnStep);
        const float2 a = before[cubo_object_pixel(centre, id.y, id.x, s)], b = after[cubo_object_pixel(further, id.y, id.x, s)];
        wave[k] = cubo_multiply(shifted[k], a - b);
    }

    // One thread per row of a slot (x the row, y the slot): the sums of the normal equations of the slot's move over the row.
    kernel void cubo_ptycho_normal(const device float2 *farField [[buffer(0)]],
                                   const device float2 *rowChange [[buffer(1)]],
                                   const device float2 *columnChange [[buffer(2)]],
                                   const device float *measured [[buffer(3)]],
                                   device float *sums [[buffer(4)]],
                                   constant CuboPtychoShape &s [[buffer(5)]],
                                   uint2 id [[thread_position_in_grid]])
    {
        const ulong row = (ulong)id.y * s.rows + id.x, first = row * s.columns;
        float rr = 0.0f, rc = 0.0f, cc = 0.0f, re = 0.0f, ce = 0.0f;
        for (uint c = 0; c < s.columns; ++c) {
            const float2 f = farField[first + c], x = rowChange[first + c], y = columnChange[first + c];
            const float wanted = measured[first + c];
            const float miss = (wanted * wanted - (f.x * f.x + f.y * f.y)) * s.scale;
            const float dr = 2.0f * (x.x * f.x + x.y * f.y) * s.scale;
            const float dc = 2.0f * (y.x * f.x + y.y * f.y) * s.scale;
            rr += dr * dr; rc += dr * dc; cc += dc * dc; re += dr * miss; ce += dc * miss;
        }
        device float *out = sums + 5 * row;
        out[0] = rr; out[1] = rc; out[2] = cc; out[3] = re; out[4] = ce;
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
    private let context: MetalPtychography
    private var shape: MetalPtychography.Shape
    private let rows: Int, columns: Int, n: Int
    private let size: Int, workers: Int, parts: (object: Int, probe: Int)
    private let forward: MPSGraphExecutable, inverse: MPSGraphExecutable
    private let object: any MTLBuffer, spectrum: any MTLBuffer
    /// The updated object, for the position correction.
    private let updated: (any MTLBuffer)?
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
        /// For the position correction: the changes of the far fields for a row and a column, and five sums for every detector row.
        let changes: [any MTLBuffer], changesData: [MPSGraphTensorData], sums: (any MTLBuffer)?

        init(_ device: any MTLDevice, size: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int, correcting: Bool) throws {
            let n = rows * columns, float = MemoryLayout<Float>.stride
            ramps = try buffer(device, 2 * float * size * (rows + columns)); centres = try buffer(device, 2 * float * size)
            measured = try buffer(device, float * size * n); residuals = try buffer(device, float * size * rows)
            wave = try buffer(device, 2 * float * size * n); shifted = try buffer(device, 2 * float * size * n)
            result = try buffer(device, 2 * float * size * n)
            let shape = [size, rows, columns].map { NSNumber(value: $0) }
            waveData = MPSGraphTensorData(wave, shape: shape, dataType: .complexFloat32)
            shiftedData = MPSGraphTensorData(shifted, shape: shape, dataType: .complexFloat32)
            resultData = MPSGraphTensorData(result, shape: shape, dataType: .complexFloat32)
            changes = correcting ? try (0..<2).map { _ in try buffer(device, 2 * float * size * n) } : []
            changesData = changes.map { MPSGraphTensorData($0, shape: shape, dataType: .complexFloat32) }
            sums = correcting ? try buffer(device, 5 * float * size * rows) : nil
            patches = PatchIndices(slots: size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        }
        deinit { patches.free() }
    }

    /// Positions per batch, for pieces of at most `count` positions: at most 256, the two sets of buffers at most
    /// ``PositionBatches/maxBytes`` unless one position needs more, and no larger than it takes to split a piece evenly, because a batch
    /// that is not full costs as much as a full one.
    static func batchSize(count: Int, pixels n: Int, correcting: Bool = false) -> Int {
        if let fixed = PositionBatches.fixedSizes { return min(fixed.batch, count) }
        let bytes = correcting ? 44 : 28      // three complex fields and the measured amplitudes; two more fields for the correction
        let most = max(1, min(256, PositionBatches.maxBytes / (2 * bytes * n)))
        let batches = (count - 1) / most + 1
        return (count - 1) / batches + 1
    }

    /// `largestPiece` is the most positions one `add` receives.
    init(largestPiece: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int, correcting: Bool) throws {
        context = try MetalPtychography.shared.get()
        guard let shapeRows = UInt32(exactly: rows), let shapeColumns = UInt32(exactly: columns), objectRows <= Int(Int32.max) / 2,
              objectColumns <= Int(Int32.max) / 2 else { throw PtychographyError.invalidInput }
        shape = .init(rows: shapeRows, columns: shapeColumns, objectRows: UInt32(objectRows), objectColumns: UInt32(objectColumns))
        self.rows = rows; self.columns = columns; n = rows * columns
        let size = Self.batchSize(count: largestPiece, pixels: rows * columns, correcting: correcting), device = context.device
        self.size = size
        workers = PositionBatches.fixedSizes?.workers ?? max(ProcessInfo.processInfo.activeProcessorCount, 1)
        parts = (min(objectRows, workers), min(rows, workers))
        object = try buffer(device, 2 * MemoryLayout<Float>.stride * objectRows * objectColumns)
        spectrum = try buffer(device, 2 * MemoryLayout<Float>.stride * rows * columns)
        updated = correcting ? try buffer(device, 2 * MemoryLayout<Float>.stride * objectRows * objectColumns) : nil
        sets = try (0..<2).map { _ in
            try Buffers(device, size: size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns, correcting: correcting)
        }
        rowFrequency = (0..<rows).map { frequency($0, rows) }; columnFrequency = (0..<columns).map { frequency($0, columns) }
        let extents = [size, rows, columns].map { NSNumber(value: $0) }
        func transform(inverse: Bool) -> MPSGraphExecutable {
            let graph = MPSGraph(), descriptor = MPSGraphFFTDescriptor()
            descriptor.inverse = inverse
            descriptor.scalingMode = inverse ? .size : .none
            let input = graph.placeholder(shape: extents, dataType: .complexFloat32, name: nil)
            let output = graph.fastFourierTransform(input, axes: [1, 2], descriptor: descriptor, name: nil)
            let options = MPSGraphCompilationDescriptor()
            options.optimizationLevel = .level0      // the default level may place work on the CPU or the Neural Engine
            return graph.compile(with: MPSGraphDevice(mtlDevice: device),
                                 feeds: [input: MPSGraphShapedType(shape: extents, dataType: .complexFloat32)],
                                 targetTensors: [output], targetOperations: nil, compilationDescriptor: options)
        }
        forward = transform(inverse: false); inverse = transform(inverse: true)
    }

    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double]) {
        let s = floats(spectrum)
        interleave(re, im, into: object)
        for k in 0..<n { s[2 * k] = Float(real[k]); s[2 * k + 1] = Float(imaginary[k]) }
    }

    private func interleave(_ re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, into buffer: any MTLBuffer) {
        let o = floats(buffer)
        for j in 0..<re.count { o[2 * j] = re.pointer[j]; o[2 * j + 1] = im.pointer[j] }
    }

    func add(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, positions: [PtychographyPosition],
             object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), to sums: UpdateSums<Float>, errors: OwnedBuffer<Float>,
             check: () throws -> Void) throws {
        try run(range, amplitudes, positions, check: check, encode: encodeUpdate) { collect($0, $1, object: object, sums, errors) }
    }

    /// The object of `begin` is still in its buffer.
    func beginCorrection(before: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), after: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
                         scale: Float) {
        guard let updated else { preconditionFailure("made without the correction") }
        interleave(after.re, after.im, into: updated)
        shape.scale = scale
    }

    func correct(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, positions: [PtychographyPosition], to normal: OwnedBuffer<Double>,
                 check: () throws -> Void) throws {
        try run(range, amplitudes, positions, check: check, encode: encodeCorrection) { batch, set in
            guard let sums = set.sums else { preconditionFailure("made without the correction") }
            let values = floats(sums)
            for (slot, position) in batch.enumerated() { for i in 0..<5 {
                var sum = 0.0
                for r in 0..<rows { sum += Double(values[5 * (slot * rows + r) + i]) }
                normal.pointer[5 * position + i] = sum
            } }
        }
    }

    /// Sends the patterns `range` through the GPU a batch at a time and calls `collect` with every finished batch, in scan order, while
    /// the next one runs.
    private func run(_ range: Range<Int>, _ amplitudes: UnsafePointer<Float>, _ positions: [PtychographyPosition], check: () throws -> Void,
                     encode: (Buffers, MPSCommandBuffer) throws -> [any MTLCommandBuffer], collect: (Range<Int>, Buffers) -> Void) throws {
        // `commands` is kept until the batch is done: it wraps the last of `parts`.
        typealias Work = (positions: Range<Int>, set: Buffers, commands: MPSCommandBuffer, parts: [any MTLCommandBuffer])
        var running: Work?
        defer { running?.parts.forEach { $0.waitUntilCompleted() } }      // on an error, wait for the batch that was handed over last
        func finish(_ work: Work) throws {
            for commands in work.parts {
                commands.waitUntilCompleted()
                if let error = commands.error { throw CuboVirtualError.metal(error.localizedDescription) }
                guard commands.status == .completed else {
                    throw CuboVirtualError.metal("command buffer status \(commands.status.rawValue)")
                }
            }
            collect(work.positions, work.set)
        }
        var first = range.lowerBound, turn = 0
        while first < range.upperBound {
            try check()
            let batch = first..<min(first + size, range.upperBound), set = sets[turn % 2]      // its last batch is added up already
            try autoreleasepool {
                fill(set, batch, positions, amplitudes + (first - range.lowerBound) * n)
                let commands = MPSCommandBuffer(from: context.queue)
                let parts = try encode(set, commands)
                commands.commit()
                let previous = running
                running = (batch, set, commands, parts)
                if let previous { try finish(previous) }
            }
            first = batch.upperBound; turn += 1
        }
        if let last = running { try finish(last) }
    }

    /// The inputs of a batch. The slots past its end keep what they hold; their results are not read.
    private func fill(_ set: Buffers, _ batch: Range<Int>, _ positions: [PtychographyPosition], _ amplitudes: UnsafePointer<Float>) {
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

    /// The command buffers a batch goes into, in order. MPSGraph may commit what is encoded so far and go on in a new buffer; `commands`
    /// then speaks for the last one only, and a failure of an earlier one would pass unseen. Two commits within one transform would hide
    /// the buffer between them; its failure is not checked here.
    private struct Encoding {
        let commands: MPSCommandBuffer
        private(set) var parts: [any MTLCommandBuffer]
        init(_ commands: MPSCommandBuffer) { self.commands = commands; parts = [commands.rootCommandBuffer] }
        mutating func transform(_ executable: MPSGraphExecutable, _ input: MPSGraphTensorData, _ output: MPSGraphTensorData) {
            _ = executable.encode(to: commands, inputs: [input], results: [output], executionDescriptor: nil)
            let root = commands.rootCommandBuffer
            if root !== parts[parts.count - 1] { parts.append(root) }
        }
    }
    private var pixels: MTLSize { MTLSize(width: columns, height: rows, depth: size) }
    private var lines: MTLSize { MTLSize(width: rows, height: size, depth: 1) }

    /// The shifted probes and the far fields, which both passes start with.
    private func encodeFarField(_ set: Buffers, _ encoding: inout Encoding) throws {
        try dispatch(encoding.commands, context.ramp, [spectrum, set.ramps, set.wave], pixels)
        encoding.transform(inverse, set.waveData, set.shiftedData)
        try dispatch(encoding.commands, context.exit, [set.shifted, object, set.centres, set.wave], pixels)
        encoding.transform(forward, set.waveData, set.resultData)
    }

    private func encodeUpdate(_ set: Buffers, _ commands: MPSCommandBuffer) throws -> [any MTLCommandBuffer] {
        var encoding = Encoding(commands)
        try encodeFarField(set, &encoding)
        try dispatch(commands, context.project, [set.result, set.measured, set.wave, set.residuals], lines)
        encoding.transform(inverse, set.waveData, set.resultData)
        return encoding.parts
    }

    private func encodeCorrection(_ set: Buffers, _ commands: MPSCommandBuffer) throws -> [any MTLCommandBuffer] {
        guard let updated, let sums = set.sums else { preconditionFailure("made without the correction") }
        var encoding = Encoding(commands)
        try encodeFarField(set, &encoding)
        for (axis, change) in set.changesData.enumerated() {
            var shape = shape
            shape.rowStep = axis == 0 ? 1 : 0; shape.columnStep = axis == 0 ? 0 : 1
            try dispatch(commands, context.change, [set.shifted, object, updated, set.centres, set.wave], pixels, shape)
            encoding.transform(forward, set.waveData, change)
        }
        try dispatch(commands, context.normal, [set.result, set.changes[0], set.changes[1], set.measured, sums], lines)
        return encoding.parts
    }

    /// One kernel over `threads`, its buffers in order and the shape after them.
    private func dispatch(_ commands: MPSCommandBuffer, _ pipeline: any MTLComputePipelineState, _ buffers: [any MTLBuffer],
                          _ threads: MTLSize, _ constants: MetalPtychography.Shape? = nil) throws {
        guard let encoder = commands.makeComputeCommandEncoder() else { throw CuboVirtualError.metal("no command encoder") }
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        var constants = constants ?? shape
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
