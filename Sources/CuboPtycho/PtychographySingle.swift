import Accelerate
import CuboCore
import CuboVirtual
import Foundation

/// The arithmetic of a ptychographic engine: `double` is the kit's reference path; `single` runs the heavy loops in Float32
/// (vDSP's Float DFT, half the memory) and agrees with `double` (object 1e-4, probe 1e-5 of its largest value) as long as no far
/// field vanishes up to rounding;
/// `SingleslicePtychography.reconstructSingle` says what happens where one does.
public enum PtychographyPrecision: Sendable, Equatable {
    case double
    case single
}

extension SingleslicePtychography {
    /// ``SingleslicePtychography/reconstruct(amplitudes:positions:object:probe:iterations:stepSize:normalizationMinimum:fixProbe:purePhaseObject:constrainObjectAmplitude:fixProbeCenterOfMass:constrainProbeAmplitude:probeAmplitudeRelativeRadius:probeAmplitudeRelativeWidth:fixProbeAperture:probeSupportMask:errorNormalization:positionCorrection:precision:isCancelled:progress:)``
    /// in Float32, for amplitudes that are already Float (no copy of the stack is made).
    ///
    /// The same update, constraints and error as the Double path; the forward and adjoint transforms, the shifted probe, the
    /// projection and the accumulations run in Float32 on vDSP's DFT, and the probe constraints (centre of mass, aperture,
    /// amplitude) run in Double once per iteration. Every detector size runs: a length vDSP's DFT takes (`2^n × {1, 3, 5, 15}`)
    /// directly, any other (165 and the like) as Bluestein's chirp-z through a Float vDSP DFT. Position correction is not
    /// available here.
    /// The positions are transformed on every core, a batch at a time, and added up in scan order: the result does not depend on the
    /// number of cores. `isCancelled` is asked before each batch and throws `CancellationError`; `progress` receives
    /// `(completedIterations, iterations)` after each iteration. The result is converted to Double.
    ///
    /// `path: .metal` runs the transforms on the GPU, up to 256 positions at a time, and the CPU adds them up in the same order. It
    /// repeats to the bit on one machine and version of the system; unlike on the CPU, another batch size may change the last digits.
    /// It throws `CuboVirtualError.noMetalDevice` or `.metal` where it cannot run, as in the iPad Simulator, and never falls back to the CPU.
    /// It has run on a Mac, never on a real iPad.
    ///
    /// Both Float32 paths agree with the Double path (object 1e-4, probe 1e-5 of its largest value) as long as no far field vanishes up to
    /// rounding. Where one does, as outside the aperture on a starting object of ones, its phase is rounding noise on every path, the Double one included: the
    /// reconstructions then go different ways, and their objects and error curves differ visibly (`docs/parity.md` has numbers).
    public static func reconstructSingle(
        amplitudes: [Float], positions: [PtychographyPosition],
        object: PtychographyArray, probe: PtychographyArray,
        iterations: Int = 8, stepSize: Double = 0.5, normalizationMinimum: Double = 1, fixProbe: Bool = false,
        purePhaseObject: Bool = false, constrainObjectAmplitude: Bool = true,
        fixProbeCenterOfMass: Bool = false, constrainProbeAmplitude: Bool = false,
        probeAmplitudeRelativeRadius: Double = 0.5, probeAmplitudeRelativeWidth: Double = 0.05,
        fixProbeAperture: Bool = false, probeSupportMask: [Bool]? = nil,
        errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy, path: ComputePath = .cpu,
        isCancelled: (() -> Bool)? = nil, progress: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Result {
        let options = SingleOptions(
            iterations: iterations, stepSize: stepSize, normalizationMinimum: normalizationMinimum, fixProbe: fixProbe,
            purePhaseObject: purePhaseObject, constrainObjectAmplitude: constrainObjectAmplitude,
            fixProbeCenterOfMass: fixProbeCenterOfMass, constrainProbeAmplitude: constrainProbeAmplitude,
            probeAmplitudeRelativeRadius: probeAmplitudeRelativeRadius, probeAmplitudeRelativeWidth: probeAmplitudeRelativeWidth,
            fixProbeAperture: fixProbeAperture, probeSupportMask: probeSupportMask)
        let n = probe.rows * probe.columns, count = positions.count
        guard count > 0, count <= Int.max / n, amplitudes.count == count * n,
              amplitudes.allSatisfy({ $0.isFinite && $0 >= 0 }) else { throw PtychographyError.invalidInput }
        let engine = try SingleEngine(
            positions: positions, largestPiece: count, object: object, probe: probe, options: options, errorNormalization: errorNormalization,
            path: path, amplitudeEnergy: { amplitudes.reduce(0) { $0 + Double($1) * Double($1) } })
        for iteration in 0..<iterations {
            try checkCancelled(isCancelled)
            engine.beginIteration()
            try amplitudes.withUnsafeBufferPointer { values in
                try engine.add(0..<count, amplitudes: values.baseAddress!, check: { try checkCancelled(isCancelled) })
            }
            engine.endIteration()
            progress?(iteration + 1, iterations)
        }
        return try engine.result()
    }

    /// The same reconstruction from a ``PtychographyAmplitudeStream``, whose amplitudes are held as Float32 or, when they do not
    /// fit in memory, made again from the cube a tile at a time in every iteration. On the CPU the result is bit identical to that of the
    /// amplitudes in one array, whatever the tiling; on Metal another tiling may change the last digits.
    /// `positions` are in the stream's order, row-major over the scan.
    ///
    /// The pass runs off the caller's actor. `isCancelled` is asked before each tile and each batch of positions and throws
    /// `CancellationError`, as does a cancelled task; `progress` receives `(completedIterations, iterations)` after each iteration.
    public static func reconstructSingle(
        amplitudes: PtychographyAmplitudeStream, positions: [PtychographyPosition],
        object: PtychographyArray, probe: PtychographyArray,
        iterations: Int = 8, stepSize: Double = 0.5, normalizationMinimum: Double = 1, fixProbe: Bool = false,
        purePhaseObject: Bool = false, constrainObjectAmplitude: Bool = true,
        fixProbeCenterOfMass: Bool = false, constrainProbeAmplitude: Bool = false,
        probeAmplitudeRelativeRadius: Double = 0.5, probeAmplitudeRelativeWidth: Double = 0.05,
        fixProbeAperture: Bool = false, probeSupportMask: [Bool]? = nil,
        errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy, path: ComputePath = .cpu,
        isCancelled: (@Sendable () -> Bool)? = nil, progress: (@Sendable (_ completed: Int, _ total: Int) -> Void)? = nil
    ) async throws -> Result {
        let options = SingleOptions(
            iterations: iterations, stepSize: stepSize, normalizationMinimum: normalizationMinimum, fixProbe: fixProbe,
            purePhaseObject: purePhaseObject, constrainObjectAmplitude: constrainObjectAmplitude,
            fixProbeCenterOfMass: fixProbeCenterOfMass, constrainProbeAmplitude: constrainProbeAmplitude,
            probeAmplitudeRelativeRadius: probeAmplitudeRelativeRadius, probeAmplitudeRelativeWidth: probeAmplitudeRelativeWidth,
            fixProbeAperture: fixProbeAperture, probeSupportMask: probeSupportMask)
        guard positions.count == amplitudes.positionCount, probe.rows == amplitudes.detectorRows,
              probe.columns == amplitudes.detectorColumns else { throw PtychographyError.invalidInput }
        return try await withInterruption(isCancelled) {
            let engine = try SingleEngine(
                positions: positions, largestPiece: amplitudes.largestTile, object: object, probe: probe, options: options,
                errorNormalization: errorNormalization, path: path, amplitudeEnergy: { amplitudes.energy })
            for iteration in 0..<iterations {
                try checkInterrupted()
                engine.beginIteration()
                try await amplitudes.forEachTile { range, values in try engine.add(range, amplitudes: values, check: checkInterrupted) }
                engine.endIteration()
                progress?(iteration + 1, iterations)
            }
            return try engine.result()
        }
    }
}

/// The options of the Float32 engine.
struct SingleOptions: Sendable {
    let iterations: Int, stepSize: Double, normalizationMinimum: Double, fixProbe: Bool
    let purePhaseObject: Bool, constrainObjectAmplitude: Bool, fixProbeCenterOfMass: Bool, constrainProbeAmplitude: Bool
    let probeAmplitudeRelativeRadius: Double, probeAmplitudeRelativeWidth: Double, fixProbeAperture: Bool, probeSupportMask: [Bool]?

    func areValid(rows: Int, columns: Int) -> Bool {
        iterations >= 0 && stepSize.isFinite && stepSize > 0
            && normalizationMinimum.isFinite && (0...1).contains(normalizationMinimum)
            && probeConstraintParametersAreValid(radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth)
            && (probeSupportMask == nil || probeSupportMask!.count == rows * columns)
    }
}

/// What the engine hands its positions to: the transforms of every position and the adding up.
protocol SingleBatches: AnyObject {
    /// The object and the probe's spectrum of an iteration.
    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double])
    /// Adds the positions `range`, whose amplitudes, `[position][row][column]`, start at `amplitudes`, to `sums` in scan order, and
    /// sets their `errors`. `check` is called before each batch and stops the pass by throwing.
    func add(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
             to sums: UpdateSums<Float>, errors: OwnedBuffer<Float>, check: () throws -> Void) throws
}

/// The Float32 reconstruction between two iterations: `beginIteration`, `add` for every position in scan order (in as many pieces as
/// the caller likes), `endIteration`. On the CPU the pieces do not change a bit of the result (see ``PositionBatches``).
private final class SingleEngine {
    private let options: SingleOptions, positions: [PtychographyPosition], divisor: Double
    private let rows: Int, columns: Int, objectRows: Int, objectColumns: Int
    private let doubleFFT: FFT2D, initialAperture: [Double], batches: any SingleBatches
    private let or: OwnedBuffer<Float>, oi: OwnedBuffer<Float>, pr: OwnedBuffer<Float>, pi: OwnedBuffer<Float>
    private let sums: UpdateSums<Float>, patternErrors: OwnedBuffer<Float>
    private var errors = [Double]()

    /// `amplitudeEnergy` is asked only when the errors are divided by it; `largestPiece` is the most positions one `add` receives.
    init(positions: [PtychographyPosition], largestPiece: Int, object: PtychographyArray, probe: PtychographyArray, options: SingleOptions,
         errorNormalization: PtychographyErrorNormalization, path: ComputePath, amplitudeEnergy: () -> Double) throws {
        let rows = probe.rows, columns = probe.columns, n = rows * columns, count = positions.count
        guard count > 0, options.areValid(rows: rows, columns: columns), positionsAreUsable(positions),
              object.rows >= rows, object.columns >= columns else { throw PtychographyError.invalidInput }
        switch errorNormalization {
        case .meanIntensity(let mean): divisor = mean * Double(count)
        case .suppliedAmplitudeEnergy: divisor = amplitudeEnergy()
        }
        guard divisor.isFinite, divisor > 0 else { throw PtychographyError.invalidInput }
        switch path {
        case .cpu:
            batches = CPUSingleBatches(positions: positions, rows: rows, columns: columns, objectRows: object.rows, objectColumns: object.columns)
        case .metal:
            #if canImport(MetalPerformanceShadersGraph)
            batches = try MetalSingleBatches(positions: positions, largestPiece: largestPiece, rows: rows, columns: columns,
                                             objectRows: object.rows, objectColumns: object.columns)
            #else
            throw CuboVirtualError.noMetalDevice
            #endif
        }
        self.options = options; self.positions = positions
        self.rows = rows; self.columns = columns; objectRows = object.rows; objectColumns = object.columns
        doubleFFT = FFT2D(rows: rows, columns: columns)
        initialAperture = options.fixProbeAperture ? fourierAmplitude(probe.real, probe.imaginary, doubleFFT) : []
        or = .init(object.real); oi = .init(object.imaginary); pr = .init(probe.real); pi = .init(probe.imaginary)
        sums = .init(objectCount: object.rows * object.columns, probeCount: n)
        patternErrors = .init(count)
    }

    deinit {
        for b in [or, oi, pr, pi, patternErrors] { b.free() }
        sums.free()
    }

    func beginIteration() {
        sums.zero()
        var spectrumReal = pr.doubles, spectrumImaginary = pi.doubles      // in Double, once per iteration
        doubleFFT.transform(&spectrumReal, &spectrumImaginary, inverse: false)
        batches.begin(object: or, oi, spectrum: spectrumReal, spectrumImaginary)
    }

    /// Adds the positions `range`, whose amplitudes, `[position][row][column]`, start at `values`.
    func add(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, check: () throws -> Void) throws {
        try batches.add(range, amplitudes: values, object: (or, oi), to: sums, errors: patternErrors, check: check)
    }

    func endIteration() {
        let objectCount = objectRows * objectColumns, n = rows * columns, stepSize = options.stepSize, m = options.normalizationMinimum
        func inverse(_ local: Float, _ maximum: Float) -> Float {
            let l = (1 - m) * Double(local), x = m * Double(maximum)
            return Float(1 / (1e-16 + l * l + x * x).squareRoot())
        }
        var maxPN: Float = 0, maxON: Float = 0
        vDSP_maxv(sums.probeIntensity.pointer, 1, &maxPN, vDSP_Length(objectCount)); vDSP_maxv(sums.objectIntensity.pointer, 1, &maxON, vDSP_Length(n))
        for j in 0..<objectCount {
            let s = Float(stepSize) * inverse(sums.probeIntensity.pointer[j], maxPN)
            or.pointer[j] += s * sums.objectRe.pointer[j]; oi.pointer[j] += s * sums.objectIm.pointer[j]
        }
        if options.constrainObjectAmplitude || options.purePhaseObject { for j in 0..<objectCount {
            let a0 = or.pointer[j], a1 = oi.pointer[j]
            let amplitude = (a0 * a0 + a1 * a1).squareRoot()
            let wanted: Float = options.purePhaseObject ? 1 : min(amplitude, 1)
            if amplitude > 0 { let scale = wanted / amplitude; or.pointer[j] = a0 * scale; oi.pointer[j] = a1 * scale }
            else { or.pointer[j] = wanted; oi.pointer[j] = 0 }
        } }
        if !options.fixProbe {
            for k in 0..<n {
                let s = Float(stepSize) * inverse(sums.objectIntensity.pointer[k], maxON)
                pr.pointer[k] += s * sums.probeRe.pointer[k]; pi.pointer[k] += s * sums.probeIm.pointer[k]
            }
            if options.fixProbeCenterOfMass || options.fixProbeAperture || options.constrainProbeAmplitude {
                var re = pr.doubles, im = pi.doubles
                if options.fixProbeCenterOfMass { centerOfMassConstraint(&re, &im, doubleFFT) }
                if options.fixProbeAperture { apertureConstraint(&re, &im, doubleFFT, aperture: initialAperture) }
                if options.constrainProbeAmplitude {
                    amplitudeConstraint(&re, &im, rows: rows, columns: columns,
                                        radius: options.probeAmplitudeRelativeRadius, width: options.probeAmplitudeRelativeWidth)
                }
                for k in 0..<n { pr.pointer[k] = Float(re[k]); pi.pointer[k] = Float(im[k]) }
            }
        }
        if let mask = options.probeSupportMask { for k in 0..<n where !mask[k] { pr.pointer[k] = 0; pi.pointer[k] = 0 } }
        let error = (0..<positions.count).reduce(0.0) { $0 + Double(patternErrors.pointer[$1]) }
        errors.append(error / divisor)
    }

    func result() throws -> SingleslicePtychography.Result {
        try .init(object: PtychographyArray(rows: objectRows, columns: objectColumns, real: or.doubles, imaginary: oi.doubles),
                  probe: PtychographyArray(rows: rows, columns: columns, real: pr.doubles, imaginary: pi.doubles),
                  errors: errors, positions: positions)
    }
}

/// The transforms on every core of the CPU, in Float32 on vDSP.
private final class CPUSingleBatches: SingleBatches {
    private let positions: [PtychographyPosition], rows: Int, columns: Int, objectColumns: Int, fft: FloatFFT2D
    private let batches: PositionBatches, stride: Int, patches: PatchIndices, parts: (object: Int, probe: Int)
    private let psrT: OwnedBuffer<Float>, psiT: OwnedBuffer<Float>      // probe spectrum, transposed
    private let ar: OwnedBuffer<Float>, ai: OwnedBuffer<Float>          // per slot: work, then the difference wave
    private let sr: OwnedBuffer<Float>, si: OwnedBuffer<Float>          // per slot: the shifted probe, natural
    private let fr: OwnedBuffer<Float>, fi: OwnedBuffer<Float>          // per worker: far field, transposed
    private let measured: OwnedBuffer<Float>                            // per worker: the measured amplitudes, transposed
    private let rowFrequency: [Double], columnFrequency: [Double]

    init(positions: [PtychographyPosition], rows: Int, columns: Int, objectRows: Int, objectColumns: Int) {
        let n = rows * columns
        self.positions = positions; self.rows = rows; self.columns = columns; self.objectColumns = objectColumns
        fft = FloatFFT2D(anyRows: rows, columns: columns)
        // per position: the shifted probe, the exit and difference waves (8 bytes a pixel each) and the worker's scratch (12)
        batches = PositionBatches(count: positions.count, bytesPerPosition: 28 * n); stride = PositionBatches.stride(n)
        psrT = .init(n); psiT = .init(n)
        ar = .init(batches.size * stride); ai = .init(batches.size * stride)
        sr = .init(batches.size * stride); si = .init(batches.size * stride)
        fr = .init(batches.workers * stride); fi = .init(batches.workers * stride); measured = .init(batches.workers * stride)
        patches = PatchIndices(slots: batches.size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        parts = UpdateSums<Float>.parts(batches, patches)
        rowFrequency = (0..<rows).map { frequency($0, rows) }; columnFrequency = (0..<columns).map { frequency($0, columns) }
    }

    deinit {
        for b in [psrT, psiT, ar, ai, sr, si, fr, fi, measured] { b.free() }
        patches.free()
    }

    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double]) {
        for r in 0..<rows { for c in 0..<columns {
            psrT.pointer[c * rows + r] = Float(real[r * columns + c])
            psiT.pointer[c * rows + r] = Float(imaginary[r * columns + c])
        } }
    }

    func add(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
             to sums: UpdateSums<Float>, errors patternErrors: OwnedBuffer<Float>, check: () throws -> Void) throws {
        let rows = rows, columns = columns, n = rows * columns, stride = stride, objectColumns = objectColumns, fft = fft
        let inverseCount = 1 / Float(n), positions = positions, patches = patches, parts = parts
        let or = object.re, oi = object.im, psrT = psrT, psiT = psiT, ar = ar, ai = ai, sr = sr, si = si, fr = fr, fi = fi
        let measured = measured, rowFrequency = rowFrequency, columnFrequency = columnFrequency
        let amplitudes = ReadOnlyFloats(base: values)
        try batches.run(range, check: check, transform: { pattern, slot, worker in
            let centre = nearestPixel(positions[pattern])
            let ar = ar.pointer + slot * stride, ai = ai.pointer + slot * stride, sr = sr.pointer + slot * stride, si = si.pointer + slot * stride
            let fr = fr.pointer + worker * stride, fi = fi.pointer + worker * stride
            let rowPhase = rowFrequency.map { -2 * Double.pi * $0 * centre.rowFraction }
            let rowCos = rowPhase.map { Float(cos($0)) }, rowSin = rowPhase.map { Float(sin($0)) }
            for c in 0..<columns {   // the inverse transform's 1/n rides on the column ramp
                let a = -2 * Double.pi * columnFrequency[c] * centre.columnFraction
                let cc = Float(cos(a)) * inverseCount, cs = Float(sin(a)) * inverseCount, base = c * rows
                for r in 0..<rows {
                    let cosine = rowCos[r] * cc - rowSin[r] * cs, sine = rowSin[r] * cc + rowCos[r] * cs
                    let a = psrT.pointer[base + r], b = psiT.pointer[base + r]
                    ar[base + r] = a * cosine - b * sine; ai[base + r] = a * sine + b * cosine
                }
            }
            fft.inverse(aRe: ar, aIm: ai, bRe: sr, bIm: si)
            patches.set(slot: slot, row: centre.row, column: centre.column)
            let rowOf = patches.rowPointer(slot: slot), columnOf = patches.columnPointer(slot: slot)
            for r in 0..<rows {
                let base = r * columns, rowStart = rowOf[r] * objectColumns
                for c in 0..<columns {
                    let k = base + c, j = rowStart + columnOf[c]
                    ar[k] = sr[k] * or.pointer[j] - si[k] * oi.pointer[j]
                    ai[k] = sr[k] * oi.pointer[j] + si[k] * or.pointer[j]
                }
            }
            fft.forward(aRe: ar, aIm: ai, bRe: fr, bIm: fi)
            // Fourier-modulus projection, in the transposed layout, with the inverse's 1/n folded in
            let target = measured.pointer + worker * stride
            vDSP_mtrans(amplitudes.base + (pattern - range.lowerBound) * n, 1, target, 1, vDSP_Length(columns), vDSP_Length(rows))
            var patternError: Float = 0
            for t in 0..<n {
                let a = fr[t], b = fi[t], wanted = target[t]
                let magnitude = (a * a + b * b).squareRoot()
                let miss = wanted - magnitude
                patternError += miss * miss
                if magnitude > 0 {
                    let scale = wanted / magnitude
                    fr[t] = (scale * a - a) * inverseCount; fi[t] = (scale * b - b) * inverseCount
                } else {
                    fr[t] = wanted * inverseCount; fi[t] = 0
                }
            }
            patternErrors.pointer[pattern] = patternError
            fft.inverse(aRe: fr, aIm: fi, bRe: ar, bIm: ai)
        }, parts: parts.object + parts.probe, add: { batch, part in
            sums.add(slots: batch.count, part: part, of: parts, patches: patches, object: (or, oi), shifted: .init(sr, si, count: n),
                     difference: .init(ar, ai, count: n))
        })
    }
}

/// Amplitudes the workers read.
private struct ReadOnlyFloats: @unchecked Sendable { let base: UnsafePointer<Float> }
