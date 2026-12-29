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
    /// directly, any other (165 and the like) as Bluestein's chirp-z through a Float vDSP DFT.
    /// The positions are transformed on every core, a batch at a time, and added up in scan order: the result does not depend on the
    /// number of cores. `isCancelled` is asked before each batch and throws `CancellationError`; `progress` receives
    /// `(completedIterations, iterations)` after each iteration. The result is converted to Double.
    ///
    /// `positionCorrection` refines the positions as in the Double path: a second pass over the amplitudes in every iteration, which about
    /// doubles its time. The sums over the detector are added in Float32 along a row or column and in Double across them, and the
    /// positions themselves are kept in Double.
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
        errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy,
        positionCorrection: PtychographyPositionCorrection? = nil, path: ComputePath = .cpu,
        isCancelled: (() -> Bool)? = nil, progress: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Result {
        let options = SingleOptions(
            iterations: iterations, stepSize: stepSize, normalizationMinimum: normalizationMinimum, fixProbe: fixProbe,
            purePhaseObject: purePhaseObject, constrainObjectAmplitude: constrainObjectAmplitude,
            fixProbeCenterOfMass: fixProbeCenterOfMass, constrainProbeAmplitude: constrainProbeAmplitude,
            probeAmplitudeRelativeRadius: probeAmplitudeRelativeRadius, probeAmplitudeRelativeWidth: probeAmplitudeRelativeWidth,
            fixProbeAperture: fixProbeAperture, probeSupportMask: probeSupportMask, positionCorrection: positionCorrection)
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
                let values = values.baseAddress!, check = { try checkCancelled(isCancelled) }
                try engine.add(0..<count, amplitudes: values, check: check)
                engine.updateObject()
                if engine.correctsPositions { try engine.correct(0..<count, amplitudes: values, check: check) }
            }
            try engine.endIteration()
            progress?(iteration + 1, iterations)
        }
        return try engine.result()
    }

    /// The same reconstruction from a ``PtychographyAmplitudeStream``, whose amplitudes are held as Float32 or, when they do not
    /// fit in memory, made again from the cube a tile at a time in every iteration. On the CPU the result is bit identical to that of the
    /// amplitudes in one array, whatever the tiling; on Metal another tiling may change the last digits.
    /// `positions` are in the stream's order, row-major over the scan. With a `positionCorrection` every iteration goes over the
    /// amplitudes twice, so a stream that is not held reads the cube twice.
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
        errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy,
        positionCorrection: PtychographyPositionCorrection? = nil, path: ComputePath = .cpu,
        isCancelled: (@Sendable () -> Bool)? = nil, progress: (@Sendable (_ completed: Int, _ total: Int) -> Void)? = nil
    ) async throws -> Result {
        let options = SingleOptions(
            iterations: iterations, stepSize: stepSize, normalizationMinimum: normalizationMinimum, fixProbe: fixProbe,
            purePhaseObject: purePhaseObject, constrainObjectAmplitude: constrainObjectAmplitude,
            fixProbeCenterOfMass: fixProbeCenterOfMass, constrainProbeAmplitude: constrainProbeAmplitude,
            probeAmplitudeRelativeRadius: probeAmplitudeRelativeRadius, probeAmplitudeRelativeWidth: probeAmplitudeRelativeWidth,
            fixProbeAperture: fixProbeAperture, probeSupportMask: probeSupportMask, positionCorrection: positionCorrection)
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
                engine.updateObject()
                if engine.correctsPositions {
                    try await amplitudes.forEachTile { range, values in try engine.correct(range, amplitudes: values, check: checkInterrupted) }
                }
                try engine.endIteration()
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
    let positionCorrection: PtychographyPositionCorrection?

    func areValid(rows: Int, columns: Int) -> Bool {
        iterations >= 0 && stepSize.isFinite && stepSize > 0
            && normalizationMinimum.isFinite && (0...1).contains(normalizationMinimum)
            && probeConstraintParametersAreValid(radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth)
            && (probeSupportMask == nil || probeSupportMask!.count == rows * columns)
            && (positionCorrection == nil || positionCorrection!.pixelDistances() != nil)
    }
}

/// What the engine hands its positions to: the transforms of every position and the adding up.
protocol SingleBatches: AnyObject {
    /// The object and the probe's spectrum of an iteration.
    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double])
    /// Adds the patterns `range`, whose amplitudes, `[position][row][column]`, start at `amplitudes`, to `sums` in scan order, and
    /// sets their `errors`. `positions` are those of the whole scan. `check` is called before each batch and stops the pass by throwing.
    func add(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, positions: [PtychographyPosition],
             object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), to sums: UpdateSums<Float>, errors: OwnedBuffer<Float>,
             check: () throws -> Void) throws
    /// Before the iteration's calls of `correct`, once its object is updated: `before` is the object given to `begin`. The intensities
    /// are multiplied by `scale`, which keeps their fourth powers within Float32 for amplitudes between about 1e-15 and 1e18.
    func beginCorrection(before: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), after: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
                         scale: Float)
    /// Sets the five sums of ``movedPositions(_:positions:initial:stepSize:limits:)`` for the patterns `range`.
    func correct(_ range: Range<Int>, amplitudes: UnsafePointer<Float>, positions: [PtychographyPosition], to normal: OwnedBuffer<Double>,
                 check: () throws -> Void) throws
}

/// The Float32 reconstruction between two iterations: `beginIteration`, `add` for every position in scan order (in as many pieces as
/// the caller likes), `updateObject`, `correct` for every position if `correctsPositions`, `endIteration`. On the CPU the pieces do not change a bit of the result (see ``PositionBatches``).
private final class SingleEngine {
    private let options: SingleOptions, initialPositions: [PtychographyPosition], divisor: Double
    private var positions: [PtychographyPosition]
    private let rows: Int, columns: Int, objectRows: Int, objectColumns: Int
    private let doubleFFT: FFT2D, initialAperture: [Double], batches: any SingleBatches
    private let or: OwnedBuffer<Float>, oi: OwnedBuffer<Float>, pr: OwnedBuffer<Float>, pi: OwnedBuffer<Float>
    private let sums: UpdateSums<Float>, patternErrors: OwnedBuffer<Float>
    /// For the position correction, else empty: the object of the iteration's start and the five sums of every position.
    private let beforeRe: OwnedBuffer<Float>, beforeIm: OwnedBuffer<Float>, normal: OwnedBuffer<Double>
    private var intensityScale: Float = 1
    private var errors = [Double]()
    var correctsPositions: Bool { options.positionCorrection != nil }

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
            batches = CPUSingleBatches(count: count, rows: rows, columns: columns, objectRows: object.rows, objectColumns: object.columns,
                                       correcting: options.positionCorrection != nil)
        case .metal:
            #if canImport(MetalPerformanceShadersGraph)
            batches = try MetalSingleBatches(largestPiece: largestPiece, rows: rows, columns: columns, objectRows: object.rows,
                                             objectColumns: object.columns, correcting: options.positionCorrection != nil)
            #else
            throw CuboVirtualError.noMetalDevice
            #endif
        }
        self.options = options; self.positions = positions; initialPositions = positions
        self.rows = rows; self.columns = columns; objectRows = object.rows; objectColumns = object.columns
        doubleFFT = FFT2D(rows: rows, columns: columns)
        initialAperture = options.fixProbeAperture ? fourierAmplitude(probe.real, probe.imaginary, doubleFFT) : []
        or = .init(object.real); oi = .init(object.imaginary); pr = .init(probe.real); pi = .init(probe.imaginary)
        sums = .init(objectCount: object.rows * object.columns, probeCount: n)
        patternErrors = .init(count)
        let correcting = options.positionCorrection != nil, objectCount = object.rows * object.columns
        beforeRe = .init(correcting ? objectCount : 0); beforeIm = .init(correcting ? objectCount : 0); normal = .init(correcting ? 5 * count : 0)
    }

    deinit {
        for b in [or, oi, pr, pi, patternErrors, beforeRe, beforeIm] { b.free() }
        sums.free(); normal.free()
    }

    func beginIteration() {
        sums.zero()
        var spectrumReal = pr.doubles, spectrumImaginary = pi.doubles      // in Double, once per iteration
        doubleFFT.transform(&spectrumReal, &spectrumImaginary, inverse: false)
        batches.begin(object: or, oi, spectrum: spectrumReal, spectrumImaginary)
        if correctsPositions {
            // a power of two near one over the mean intensity of the far fields, taken as the probe's times the object's: it changes the
            // range, not the digits
            func meanIntensity(_ re: [Double], _ im: [Double]) -> Double {
                var sum = 0.0
                for k in re.indices { sum += re[k] * re[k] + im[k] * im[k] }
                return sum / Double(re.count)
            }
            let mean = meanIntensity(spectrumReal, spectrumImaginary) * meanIntensity(or.doubles, oi.doubles)
            intensityScale = mean.isNormal ? Float(sign: .plus, exponent: min(max(-Int(mean.exponent), -126), 127), significand: 1) : 1
        }
    }

    /// Adds the positions `range`, whose amplitudes, `[position][row][column]`, start at `values`.
    func add(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, check: () throws -> Void) throws {
        try batches.add(range, amplitudes: values, positions: positions, object: (or, oi), to: sums, errors: patternErrors, check: check)
    }

    /// The step of the object or the probe where the sum of the other's intensity is `local`.
    private func step(_ local: Float, _ maximum: Float) -> Float {
        let m = options.normalizationMinimum, l = (1 - m) * Double(local), x = m * Double(maximum)
        return Float(options.stepSize) * Float(1 / (1e-16 + l * l + x * x).squareRoot())
    }

    /// Adds the object's gradient, once every position is in.
    func updateObject() {
        let objectCount = objectRows * objectColumns
        if correctsPositions {
            beforeRe.pointer.update(from: or.pointer, count: objectCount); beforeIm.pointer.update(from: oi.pointer, count: objectCount)
        }
        var maximum: Float = 0
        vDSP_maxv(sums.probeIntensity.pointer, 1, &maximum, vDSP_Length(objectCount))
        for j in 0..<objectCount {
            let s = step(sums.probeIntensity.pointer[j], maximum)
            or.pointer[j] += s * sums.objectRe.pointer[j]; oi.pointer[j] += s * sums.objectIm.pointer[j]
        }
        if correctsPositions { batches.beginCorrection(before: (beforeRe, beforeIm), after: (or, oi), scale: intensityScale) }
    }

    /// Compares the positions `range`, whose amplitudes start at `values`, with the far fields next to them. They move in `endIteration`.
    func correct(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, check: () throws -> Void) throws {
        try batches.correct(range, amplitudes: values, positions: positions, to: normal, check: check)
    }

    /// Moves the positions, which py4DSTEM does before the amplitude cap, then the constraints and the probe.
    func endIteration() throws {
        let objectCount = objectRows * objectColumns, n = rows * columns
        if let correction = options.positionCorrection, let limits = correction.pixelDistances() {
            positions = try movedPositions(normal, positions: positions, initial: initialPositions, stepSize: correction.stepSize, limits: limits)
            if correction.constrainCenterOfMass { positions = recentred(positions, to: initialPositions) }
        }
        if options.constrainObjectAmplitude || options.purePhaseObject { for j in 0..<objectCount {
            let a0 = or.pointer[j], a1 = oi.pointer[j]
            let amplitude = (a0 * a0 + a1 * a1).squareRoot()
            let wanted: Float = options.purePhaseObject ? 1 : min(amplitude, 1)
            if amplitude > 0 { let scale = wanted / amplitude; or.pointer[j] = a0 * scale; oi.pointer[j] = a1 * scale }
            else { or.pointer[j] = wanted; oi.pointer[j] = 0 }
        } }
        if !options.fixProbe {
            var maximum: Float = 0
            vDSP_maxv(sums.objectIntensity.pointer, 1, &maximum, vDSP_Length(n))
            for k in 0..<n {
                let s = step(sums.objectIntensity.pointer[k], maximum)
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
    private let rows: Int, columns: Int, objectColumns: Int, fft: FloatFFT2D
    private let batches: PositionBatches, stride: Int, patches: PatchIndices, parts: (object: Int, probe: Int)
    private let spectrum: ShiftedProbe
    private let ar: OwnedBuffer<Float>, ai: OwnedBuffer<Float>          // per slot: work, then the difference wave
    private let sr: OwnedBuffer<Float>, si: OwnedBuffer<Float>          // per slot: the shifted probe, natural
    private let fr: OwnedBuffer<Float>, fi: OwnedBuffer<Float>          // per worker: far field, transposed
    private let measured: OwnedBuffer<Float>                            // per worker: the measured amplitudes, transposed
    private let changes: OwnedBuffer<Float>                             // per worker, for the correction: two more far fields, transposed
    private var correction: (before: Field, after: Field, scale: Float)?
    private typealias Field = (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>)

    init(count: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int, correcting: Bool) {
        let n = rows * columns
        self.rows = rows; self.columns = columns; self.objectColumns = objectColumns
        fft = FloatFFT2D(anyRows: rows, columns: columns)
        // per position: the shifted probe, the exit and difference waves (8 bytes a pixel each) and the worker's scratch (12, or 28)
        batches = PositionBatches(count: count, bytesPerPosition: (correcting ? 44 : 28) * n); stride = PositionBatches.stride(n)
        spectrum = ShiftedProbe(rows: rows, columns: columns, fft: fft)
        ar = .init(batches.size * stride); ai = .init(batches.size * stride)
        sr = .init(batches.size * stride); si = .init(batches.size * stride)
        fr = .init(batches.workers * stride); fi = .init(batches.workers * stride); measured = .init(batches.workers * stride)
        changes = .init(correcting ? 4 * batches.workers * stride : 0)
        patches = PatchIndices(slots: batches.size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        parts = UpdateSums<Float>.parts(batches, patches)
    }

    deinit {
        for b in [ar, ai, sr, si, fr, fi, measured, changes] { b.free() }
        patches.free(); spectrum.free()
    }

    func begin(object re: OwnedBuffer<Float>, _ im: OwnedBuffer<Float>, spectrum real: [Double], _ imaginary: [Double]) {
        spectrum.set(real, imaginary)
    }

    func add(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, positions: [PtychographyPosition],
             object: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), to sums: UpdateSums<Float>, errors patternErrors: OwnedBuffer<Float>,
             check: () throws -> Void) throws {
        let rows = rows, columns = columns, n = rows * columns, stride = stride, objectColumns = objectColumns, fft = fft
        let inverseCount = 1 / Float(n), patches = patches, parts = parts, spectrum = spectrum
        let or = object.re, oi = object.im, ar = ar, ai = ai, sr = sr, si = si, fr = fr, fi = fi, measured = measured
        let amplitudes = ReadOnlyFloats(base: values)
        try batches.run(range, check: check, transform: { pattern, slot, worker in
            let centre = nearestPixel(positions[pattern])
            let ar = ar.pointer + slot * stride, ai = ai.pointer + slot * stride, sr = sr.pointer + slot * stride, si = si.pointer + slot * stride
            let fr = fr.pointer + worker * stride, fi = fi.pointer + worker * stride
            spectrum.shift(by: (centre.rowFraction, centre.columnFraction), into: sr, si, work: ar, ai)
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

    func beginCorrection(before: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>), after: (re: OwnedBuffer<Float>, im: OwnedBuffer<Float>),
                         scale: Float) {
        correction = (before, after, scale)
    }

    func correct(_ range: Range<Int>, amplitudes values: UnsafePointer<Float>, positions: [PtychographyPosition], to normal: OwnedBuffer<Double>,
                 check: () throws -> Void) throws {
        guard let (before, after, scale) = correction else { preconditionFailure("correct before beginCorrection") }
        let rows = rows, columns = columns, n = rows * columns, stride = stride, fft = fft, patches = patches, spectrum = spectrum
        let ar = ar, ai = ai, sr = sr, si = si, fr = fr, fi = fi, measured = measured, changes = changes
        let amplitudes = ReadOnlyFloats(base: values)
        try batches.run(range, check: check, transform: { pattern, slot, worker in
            let centre = nearestPixel(positions[pattern])
            let ar = ar.pointer + slot * stride, ai = ai.pointer + slot * stride, sr = sr.pointer + slot * stride, si = si.pointer + slot * stride
            let fr = fr.pointer + worker * stride, fi = fi.pointer + worker * stride
            let rowRe = changes.pointer + 4 * worker * stride, rowIm = rowRe + stride, columnRe = rowIm + stride, columnIm = columnRe + stride
            spectrum.shift(by: (centre.rowFraction, centre.columnFraction), into: sr, si, work: ar, ai)
            patches.set(slot: slot, row: centre.row, column: centre.column)
            patches.forEachPixel(slot: slot) { k, j in
                let a = before.re.pointer[j], b = before.im.pointer[j]
                ar[k] = sr[k] * a - si[k] * b; ai[k] = sr[k] * b + si[k] * a
            }
            fft.forward(aRe: ar, aIm: ai, bRe: fr, bIm: fi)
            // The far field minus that of the updated object read one row (column) further. The objects are subtracted before the
            // transform, not the far fields after it, whose rounding would weigh as much as a small change.
            func change(_ row: Int, _ column: Int, into re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>) {
                patches.set(slot: slot, row: centre.row, column: centre.column)
                patches.forEachPixel(slot: slot) { k, j in ar[k] = before.re.pointer[j]; ai[k] = before.im.pointer[j] }
                patches.set(slot: slot, row: centre.row + row, column: centre.column + column)
                patches.forEachPixel(slot: slot) { k, j in
                    let a = ar[k] - after.re.pointer[j], b = ai[k] - after.im.pointer[j]
                    ar[k] = sr[k] * a - si[k] * b; ai[k] = sr[k] * b + si[k] * a
                }
                fft.forward(aRe: ar, aIm: ai, bRe: re, bIm: im)
            }
            change(1, 0, into: rowRe, rowIm)
            change(0, 1, into: columnRe, columnIm)
            let target = measured.pointer + worker * stride
            vDSP_mtrans(amplitudes.base + (pattern - range.lowerBound) * n, 1, target, 1, vDSP_Length(columns), vDSP_Length(rows))
            let out = normal.pointer + 5 * pattern
            for i in 0..<5 { out[i] = 0 }
            for line in 0..<columns {      // a detector column in Float32, the columns in Double
                var rr: Float = 0, rc: Float = 0, cc: Float = 0, re: Float = 0, ce: Float = 0
                for t in line * rows..<(line + 1) * rows {
                    let a = fr[t], b = fi[t], wanted = target[t]
                    let miss = (wanted * wanted - (a * a + b * b)) * scale
                    let dr = 2 * (rowRe[t] * a + rowIm[t] * b) * scale
                    let dc = 2 * (columnRe[t] * a + columnIm[t] * b) * scale
                    rr += dr * dr; rc += dr * dc; cc += dc * dc; re += dr * miss; ce += dc * miss
                }
                out[0] += Double(rr); out[1] += Double(rc); out[2] += Double(cc); out[3] += Double(re); out[4] += Double(ce)
            }
        }, parts: 0, add: { _, _ in })
    }
}

/// The probe's spectrum of an iteration, transposed, and the probe shifted by a fraction of a pixel.
private struct ShiftedProbe: Sendable {
    private let rows: Int, columns: Int, fft: FloatFFT2D, re: OwnedBuffer<Float>, im: OwnedBuffer<Float>
    private let rowFrequency: [Double], columnFrequency: [Double]

    init(rows: Int, columns: Int, fft: FloatFFT2D) {
        self.rows = rows; self.columns = columns; self.fft = fft
        re = .init(rows * columns); im = .init(rows * columns)
        rowFrequency = (0..<rows).map { frequency($0, rows) }; columnFrequency = (0..<columns).map { frequency($0, columns) }
    }
    func free() { re.free(); im.free() }

    func set(_ real: [Double], _ imaginary: [Double]) {
        for r in 0..<rows { for c in 0..<columns {
            re.pointer[c * rows + r] = Float(real[r * columns + c]); im.pointer[c * rows + r] = Float(imaginary[r * columns + c])
        } }
    }

    /// Writes the shifted probe, in the natural layout, to `sr`, `si`; `ar`, `ai` are overwritten.
    func shift(by fraction: (row: Double, column: Double), into sr: UnsafeMutablePointer<Float>, _ si: UnsafeMutablePointer<Float>,
               work ar: UnsafeMutablePointer<Float>, _ ai: UnsafeMutablePointer<Float>) {
        let inverseCount = 1 / Float(rows * columns)
        let rowPhase = rowFrequency.map { -2 * Double.pi * $0 * fraction.row }
        let rowCos = rowPhase.map { Float(cos($0)) }, rowSin = rowPhase.map { Float(sin($0)) }
        for c in 0..<columns {   // the inverse transform's 1/n rides on the column ramp
            let a = -2 * Double.pi * columnFrequency[c] * fraction.column
            let cc = Float(cos(a)) * inverseCount, cs = Float(sin(a)) * inverseCount, base = c * rows
            for r in 0..<rows {
                let cosine = rowCos[r] * cc - rowSin[r] * cs, sine = rowSin[r] * cc + rowCos[r] * cs
                let a = re.pointer[base + r], b = im.pointer[base + r]
                ar[base + r] = a * cosine - b * sine; ai[base + r] = a * sine + b * cosine
            }
        }
        fft.inverse(aRe: ar, aIm: ai, bRe: sr, bIm: si)
    }
}

/// Amplitudes the workers read.
private struct ReadOnlyFloats: @unchecked Sendable { let base: UnsafePointer<Float> }
