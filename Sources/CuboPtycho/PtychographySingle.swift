import Accelerate
import CuboCore
import Foundation

/// The arithmetic of a ptychographic engine: `double` is the kit's reference path; `single` runs the heavy loops in Float32
/// (vDSP's Float DFT, half the memory) and agrees with `double` to 1e-5 relative to the object's scale (the upstream float32 tolerance).
public enum PtychographyPrecision: Sendable, Equatable {
    case double
    case single
}

extension SingleslicePtychography {
    /// ``SingleslicePtychography/reconstruct(amplitudes:positions:object:probe:iterations:stepSize:normalizationMinimum:fixProbe:purePhaseObject:constrainObjectAmplitude:fixProbeCenterOfMass:constrainProbeAmplitude:probeAmplitudeRelativeRadius:probeAmplitudeRelativeWidth:fixProbeAperture:probeSupportMask:errorNormalization:positionCorrection:precision:isCancelled:progress:)``
    /// in Float32, for amplitudes that are already Float (no Double copy of the stack is made).
    ///
    /// The same update, constraints and error as the Double path; the forward and adjoint transforms, the shifted probe, the
    /// projection and the accumulations run in Float32 on vDSP's DFT, and the probe constraints (centre of mass, aperture,
    /// amplitude) run in Double once per iteration. Every detector size runs: a length vDSP's DFT takes (`2^n × {1, 3, 5, 15}`)
    /// directly, any other (165 and the like) as Bluestein's chirp-z through a Float vDSP DFT. Position correction is not
    /// available here.
    /// The positions are transformed on every core, a batch at a time, and added up in scan order: the result does not depend on the
    /// number of cores. `isCancelled` is asked before each batch and throws `CancellationError`; `progress` receives
    /// `(completedIterations, iterations)` after each iteration. The result is converted to Double.
    public static func reconstructSingle(
        amplitudes: [Float], positions: [PtychographyPosition],
        object: PtychographyArray, probe: PtychographyArray,
        iterations: Int = 8, stepSize: Double = 0.5, normalizationMinimum: Double = 1, fixProbe: Bool = false,
        purePhaseObject: Bool = false, constrainObjectAmplitude: Bool = true,
        fixProbeCenterOfMass: Bool = false, constrainProbeAmplitude: Bool = false,
        probeAmplitudeRelativeRadius: Double = 0.5, probeAmplitudeRelativeWidth: Double = 0.05,
        fixProbeAperture: Bool = false, probeSupportMask: [Bool]? = nil,
        errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy,
        isCancelled: (() -> Bool)? = nil, progress: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Result {
        let rows = probe.rows, columns = probe.columns, n = rows * columns, count = positions.count
        let objectRows = object.rows, objectColumns = object.columns
        guard count > 0, count <= Int.max / n, amplitudes.count == count * n,
              amplitudes.allSatisfy({ $0.isFinite && $0 >= 0 }),
              iterations >= 0, stepSize.isFinite, stepSize > 0,
              normalizationMinimum.isFinite, (0...1).contains(normalizationMinimum),
              positionsAreUsable(positions), probeConstraintParametersAreValid(radius: probeAmplitudeRelativeRadius,
                                                                               width: probeAmplitudeRelativeWidth),
              objectRows >= rows, objectColumns >= columns,
              probeSupportMask == nil || probeSupportMask!.count == n else { throw PtychographyError.invalidInput }
        let fft = FloatFFT2D(anyRows: rows, columns: columns)
        let divisor: Double
        switch errorNormalization {
        case .meanIntensity(let mean): divisor = mean * Double(count)
        case .suppliedAmplitudeEnergy: divisor = amplitudes.reduce(0) { $0 + Double($1) * Double($1) }
        }
        guard divisor.isFinite, divisor > 0 else { throw PtychographyError.invalidInput }

        let doubleFFT = FFT2D(rows: rows, columns: columns)
        let initialAperture = fixProbeAperture ? fourierAmplitude(probe.real, probe.imaginary, doubleFFT) : []
        let inverseCount = 1 / Float(n)

        // measured amplitudes in the spectrum's transposed layout (columns x rows), once
        let measured = OwnedBuffer<Float>(count * n); defer { measured.free() }
        amplitudes.withUnsafeBufferPointer { source in
            for pattern in 0..<count {
                vDSP_mtrans(source.baseAddress! + pattern * n, 1, measured.pointer + pattern * n, 1,
                            vDSP_Length(columns), vDSP_Length(rows))
            }
        }

        let objectCount = objectRows * objectColumns
        // per position: the shifted probe, the exit and difference waves (8 bytes a pixel each) and the worker's scratch
        let batches = PositionBatches(count: count, bytesPerPosition: 24 * n), stride = PositionBatches.stride(n)
        let or = OwnedBuffer<Float>(object.real), oi = OwnedBuffer<Float>(object.imaginary)
        let pr = OwnedBuffer<Float>(probe.real), pi = OwnedBuffer<Float>(probe.imaginary)
        let sums = UpdateSums<Float>(objectCount: objectCount, probeCount: n)
        let psrT = OwnedBuffer<Float>(n), psiT = OwnedBuffer<Float>(n)                         // probe spectrum, transposed
        let ar = OwnedBuffer<Float>(batches.size * stride), ai = OwnedBuffer<Float>(batches.size * stride)   // per slot: work, then the difference wave
        let sr = OwnedBuffer<Float>(batches.size * stride), si = OwnedBuffer<Float>(batches.size * stride)   // per slot: the shifted probe, natural
        let fr = OwnedBuffer<Float>(batches.workers * stride), fi = OwnedBuffer<Float>(batches.workers * stride)   // per worker: far field, transposed
        let patternErrors = OwnedBuffer<Float>(count)
        let patches = PatchIndices(slots: batches.size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        defer {
            for b in [or, oi, pr, pi, psrT, psiT, ar, ai, sr, si, fr, fi, patternErrors] { b.free() }
            sums.free(); patches.free()
        }
        let parts = UpdateSums<Float>.parts(batches, patches)

        let rowFrequency = (0..<rows).map { frequency($0, rows) }, columnFrequency = (0..<columns).map { frequency($0, columns) }

        var errors = [Double]()
        let m = normalizationMinimum
        func inverse(_ local: Float, _ maximum: Float) -> Float {
            let l = (1 - m) * Double(local), x = m * Double(maximum)
            return Float(1 / (1e-16 + l * l + x * x).squareRoot())
        }
        for iteration in 0..<iterations {
            try checkCancelled(isCancelled)
            sums.zero()
            // the probe spectrum in Double (once per iteration), kept transposed in Float
            var spectrumReal = pr.doubles, spectrumImaginary = pi.doubles
            doubleFFT.transform(&spectrumReal, &spectrumImaginary, inverse: false)
            for r in 0..<rows { for c in 0..<columns {
                psrT.pointer[c * rows + r] = Float(spectrumReal[r * columns + c])
                psiT.pointer[c * rows + r] = Float(spectrumImaginary[r * columns + c])
            } }
            try batches.run(isCancelled: isCancelled, transform: { pattern, slot, worker in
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
                let target = measured.pointer + pattern * n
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
            }, parts: parts.object + parts.probe, add: { range, part in
                sums.add(slots: range.count, part: part, of: parts, patches: patches, object: (or, oi), shifted: (sr, si),
                         difference: (ar, ai))
            })
            let error = (0..<count).reduce(0.0) { $0 + Double(patternErrors.pointer[$1]) }
            var maxPN: Float = 0, maxON: Float = 0
            vDSP_maxv(sums.probeIntensity.pointer, 1, &maxPN, vDSP_Length(objectCount)); vDSP_maxv(sums.objectIntensity.pointer, 1, &maxON, vDSP_Length(n))
            for j in 0..<objectCount {
                let s = Float(stepSize) * inverse(sums.probeIntensity.pointer[j], maxPN)
                or.pointer[j] += s * sums.objectRe.pointer[j]; oi.pointer[j] += s * sums.objectIm.pointer[j]
            }
            if constrainObjectAmplitude || purePhaseObject { for j in 0..<objectCount {
                let a0 = or.pointer[j], a1 = oi.pointer[j]
                let amplitude = (a0 * a0 + a1 * a1).squareRoot()
                let wanted: Float = purePhaseObject ? 1 : min(amplitude, 1)
                if amplitude > 0 { let scale = wanted / amplitude; or.pointer[j] = a0 * scale; oi.pointer[j] = a1 * scale }
                else { or.pointer[j] = wanted; oi.pointer[j] = 0 }
            } }
            if !fixProbe {
                for k in 0..<n {
                    let s = Float(stepSize) * inverse(sums.objectIntensity.pointer[k], maxON)
                    pr.pointer[k] += s * sums.probeRe.pointer[k]; pi.pointer[k] += s * sums.probeIm.pointer[k]
                }
                if fixProbeCenterOfMass || fixProbeAperture || constrainProbeAmplitude {
                    var re = pr.doubles, im = pi.doubles
                    if fixProbeCenterOfMass { centerOfMassConstraint(&re, &im, doubleFFT) }
                    if fixProbeAperture { apertureConstraint(&re, &im, doubleFFT, aperture: initialAperture) }
                    if constrainProbeAmplitude {
                        amplitudeConstraint(&re, &im, rows: rows, columns: columns,
                                            radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth)
                    }
                    for k in 0..<n { pr.pointer[k] = Float(re[k]); pi.pointer[k] = Float(im[k]) }
                }
            }
            if let mask = probeSupportMask { for k in 0..<n where !mask[k] { pr.pointer[k] = 0; pi.pointer[k] = 0 } }
            errors.append(error / divisor)
            progress?(iteration + 1, iterations)
        }
        return try Result(object: PtychographyArray(rows: objectRows, columns: objectColumns, real: or.doubles, imaginary: oi.doubles),
                          probe: PtychographyArray(rows: rows, columns: columns, real: pr.doubles, imaginary: pi.doubles),
                          errors: errors, positions: positions)
    }
}
