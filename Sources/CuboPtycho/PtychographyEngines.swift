import Foundation
import CuboCore

/// What a mixed-state engine adds to its error for a far-field pixel whose summed state intensity is exactly zero.
public enum MixedstateZeroPixelError: Sendable, Equatable {
    /// py4DSTEM: an infinite term (it divides by an amplitude it has set to infinity), so the iteration's error is infinite.
    case reference
    /// A finite term, the measured intensity there (`measured^2`): the kit's behaviour before 0.5.0.
    case finite
}

/// A finite stack of equally sized complex grids: probe states or object slices, `[index][row][column]`, Double.
public struct PtychographyStack: Sendable {
    /// Number of grids, and the rows and columns of each.
    public let count: Int, rows: Int, columns: Int
    /// Real samples, `[index][row][column]`.
    public let real: [Double]
    /// Imaginary samples, `[index][row][column]`.
    public let imaginary: [Double]
    /// Validates positive dimensions, lengths and finite samples.
    public init(count: Int, rows: Int, columns: Int, real: [Double], imaginary: [Double]) throws {
        guard count > 0, rows > 1, columns > 1, rows <= Int.max / columns, count <= Int.max / (rows * columns),
              real.count == count * rows * columns, imaginary.count == real.count,
              real.allSatisfy(\.isFinite), imaginary.allSatisfy(\.isFinite) else { throw PtychographyError.invalidInput }
        self.count = count; self.rows = rows; self.columns = columns; self.real = real; self.imaginary = imaginary
    }
    /// Stacks grids of one shape.
    public init(_ arrays: [PtychographyArray]) throws {
        guard let first = arrays.first, arrays.allSatisfy({ $0.rows == first.rows && $0.columns == first.columns }) else {
            throw PtychographyError.invalidInput
        }
        try self.init(count: arrays.count, rows: first.rows, columns: first.columns,
                      real: arrays.flatMap(\.real), imaginary: arrays.flatMap(\.imaginary))
    }
    /// The grid at `index`.
    public func array(at index: Int) throws -> PtychographyArray {
        guard (0..<count).contains(index) else { throw PtychographyError.invalidInput }
        let n = rows * columns
        return try PtychographyArray(rows: rows, columns: columns, real: Array(real[index*n..<(index+1)*n]),
                                     imaginary: Array(imaginary[index*n..<(index+1)*n]))
    }
}

// MARK: - shared kernels

/// The spectra times the phase ramp of a shift by the fractional (`dr`, `dc`) pixels, each into the pair of grids `into` gives for it.
private func multiplyRamp(_ spectra: [(re: [Double], im: [Double])], _ rowFrequency: [Double], _ columnFrequency: [Double], _ dr: Double, _ dc: Double,
                          into target: (_ index: Int) -> (UnsafeMutablePointer<Double>, UnsafeMutablePointer<Double>)) {
    let columns = columnFrequency.count, targets = spectra.indices.map(target)
    for r in rowFrequency.indices { for c in 0..<columns {
        let phase = -2 * Double.pi * (rowFrequency[r]*dr+columnFrequency[c]*dc)
        let cosine = cos(phase), sine = sin(phase), k = r*columns+c
        for (s, grid) in targets.enumerated() {
            let a = spectra[s].re[k], b = spectra[s].im[k]
            grid.0[k] = a*cosine-b*sine; grid.1[k] = a*sine+b*cosine
        }
    } }
}

/// py4DSTEM's update normalisation `1 / sqrt(1e-16 + ((1-m) local)^2 + (m max)^2)`.
private func updateNormalization(_ local: Double, _ maximum: Double, _ m: Double) -> Double {
    1 / sqrt(1e-16 + pow((1-m)*local,2) + pow(m*maximum,2))
}

private func commonInputsAreValid(amplitudes: [Double], positions: [PtychographyPosition], probeCount n: Int,
                                  iterations: Int, stepSize: Double, normalizationMinimum: Double,
                                  radius: Double, width: Double) -> Bool {
    let count = positions.count
    return count > 0 && n > 0 && count <= Int.max / n && amplitudes.count == count*n
        && amplitudes.allSatisfy({ $0.isFinite && $0 >= 0 })
        && iterations >= 0 && stepSize.isFinite && stepSize > 0
        && normalizationMinimum.isFinite && (0...1).contains(normalizationMinimum)
        && positionsAreUsable(positions) && probeConstraintParametersAreValid(radius: radius, width: width)
}

/// The object update of one iteration for one plane: step times the accumulated gradient, normalised.
private func applyObjectUpdate(_ re: inout [Double], _ im: inout [Double], plane: Int, _ sums: LayeredSums, step: Double, m: Double) {
    let first = plane * sums.planeCount, norm = sums.weight.pointer + first
    let maximum = UnsafeBufferPointer(start: norm, count: sums.planeCount).max()!
    for j in 0..<sums.planeCount {
        let s = step * updateNormalization(norm[j], maximum, m)
        re[first+j] += s*sums.objectRe.pointer[first+j]; im[first+j] += s*sums.objectIm.pointer[first+j]
    }
}

/// py4DSTEM `_object_threshold_constraint`: amplitude capped at 1, or set to 1 for a pure-phase object.
private func threshold(_ re: inout Double, _ im: inout Double, pure: Bool) {
    let amplitude = hypot(re, im), phase = atan2(im, re)
    let a = pure ? 1 : min(amplitude, 1)
    re = a*cos(phase); im = a*sin(phase)
}

// MARK: - mixed state

/// CPU full-batch mixed-state ptychography after py4DSTEM's `MixedstatePtychography`: several mutually incoherent probe
/// states share one complex object; the detector intensity is the sum over states. Fixed positions, Double.
public enum MixedstatePtychography {
    /// Object, probe states (ordered by decreasing intensity when orthogonalised) and per-iteration normalised errors.
    public struct Result: Sendable {
        /// Reconstructed object.
        public let object: PtychographyArray
        /// Reconstructed corner-centred probe states.
        public let probes: PtychographyStack
        /// Per-iteration normalised squared amplitude residual measured before each update.
        public let errors: [Double]
    }

    /// Reconstructs from corner-centred amplitudes `[position][row][column]`.
    ///
    /// The update is py4DSTEM's gradient descent: far-field amplitude `sqrt(sum_states |F_s|^2)` replaced by the measured one
    /// for every state at once, object and probe updates normalised by the summed state intensity. After each iteration, and
    /// only when the probes are not fixed, in py4DSTEM's order: `fixProbeCenterOfMass` shifts all states by the centre of
    /// mass of state 0; `constrainProbeAmplitude` applies the top-hat to each state; `orthogonalizeProbes` replaces the states
    /// by the eigenvectors of their Gram matrix, sorted by decreasing intensity (also when `fixProbe` is set, as in
    /// py4DSTEM; pass `orthogonalizeProbes: false` to keep fixed states untouched). The overall phase of each orthogonalised
    /// state is an eigenvector convention (LAPACK's differs from this one's) and does not affect the object, the errors or any
    /// intensity. An exactly zero far-field pixel gives no update; its error term is infinite as in py4DSTEM (which sets the
    /// amplitude there to infinity, so the iteration's error is infinite) unless `zeroFarFieldPixelError` is `.finite`,
    /// where it contributes `measured^2`. `errorNormalization` is as for ``SingleslicePtychography``.
    ///
    /// The positions are transformed on every core, a batch at a time (at most four per core; the buffers take at most 256 MB, unless a
    /// single position needs more), and added up in scan order: the result does not depend on the number of cores. `isCancelled` is
    /// asked before each batch and throws `CancellationError`; `progress` receives `(completedIterations, iterations)` after each
    /// iteration, as in ``SingleslicePtychography``.
    public static func reconstruct(amplitudes: [Double], positions: [PtychographyPosition],
                                   object: PtychographyArray, probes: PtychographyStack,
                                   iterations: Int = 8, stepSize: Double = 0.5, normalizationMinimum: Double = 1,
                                   fixProbe: Bool = false, purePhaseObject: Bool = false,
                                   fixProbeCenterOfMass: Bool = false, constrainProbeAmplitude: Bool = false,
                                   probeAmplitudeRelativeRadius: Double = 0.5, probeAmplitudeRelativeWidth: Double = 0.05,
                                   orthogonalizeProbes: Bool = true, fixProbeAperture: Bool = false,
                                   probeSupportMask: [Bool]? = nil,
                                   errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy,
                                   zeroFarFieldPixelError: MixedstateZeroPixelError = .reference,
                                   isCancelled: (() -> Bool)? = nil,
                                   progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> Result {
        let n = probes.rows * probes.columns, count = positions.count, states = probes.count
        guard commonInputsAreValid(amplitudes: amplitudes, positions: positions, probeCount: n, iterations: iterations,
                                   stepSize: stepSize, normalizationMinimum: normalizationMinimum,
                                   radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth),
              object.rows >= probes.rows, object.columns >= probes.columns,
              probeSupportMask == nil || probeSupportMask!.count == n else { throw PtychographyError.invalidInput }
        guard let intensity = errorNormalization.divisor(amplitudes: amplitudes, positionCount: count) else {
            throw PtychographyError.invalidInput
        }
        let rows = probes.rows, columns = probes.columns, fft = FFT2D(rows: rows, columns: columns)
        let initialAperture = fixProbeAperture ? fourierAmplitude(Array(probes.real[0..<n]), Array(probes.imaginary[0..<n]), fft) : []
        var or = object.real, oi = object.imaginary, pr = probes.real, pi = probes.imaginary
        var errors = [Double]()
        let m = normalizationMinimum
        let sums = LayeredSums(positions: count, layers: states, planes: 1, probes: states, rows: rows, columns: columns,
                               objectRows: object.rows, objectColumns: object.columns, scratch: fft.usesDFT)
        defer { sums.free() }
        let rowFrequency = (0..<rows).map { frequency($0, rows) }, columnFrequency = (0..<columns).map { frequency($0, columns) }
        for iteration in 0..<iterations {
            let spectra = (0..<states).map { s in
                var re = Array(pr[s*n..<(s+1)*n]), im = Array(pi[s*n..<(s+1)*n])
                fft.transform(&re, &im, inverse: false)
                return (re: re, im: im)
            }
            let error = try sums.iterate(object: (or, oi), check: { try checkCancelled(isCancelled) }) { pattern, slot, at, or, oi in
                let centre = nearestPixel(positions[pattern])
                sums.patches.set(slot: slot, row: centre.row, column: centre.column)
                let farField = at.objectIntensity, term = at.error
                farField.update(repeating: 0, count: n)
                // the shifted states and their far fields, where their terms will go
                multiplyRamp(spectra, rowFrequency, columnFrequency, centre.rowFraction, centre.columnFraction) { (at.objectRe($0), at.objectIm($0)) }
                for s in 0..<states {
                    let (sr, si, fr, fi) = (at.objectRe(s), at.objectIm(s), at.probeRe(s), at.probeIm(s))
                    fft.transform(real: sr, imaginary: si, inverse: true, scratch: at.scratch)
                    sums.patches.forEachPixel(slot: slot) { k, j in
                        fr[k] = sr[k]*or[j]-si[k]*oi[j]; fi[k] = sr[k]*oi[j]+si[k]*or[j]
                    }
                    fft.transform(real: fr, imaginary: fi, inverse: false, scratch: at.scratch)
                    for k in 0..<n { farField[k] += fr[k]*fr[k]+fi[k]*fi[k] }
                }
                let factor = farField
                for k in 0..<n {
                    let amplitude = farField[k].squareRoot(), measured = amplitudes[pattern*n+k]
                    if amplitude == 0 {
                        // py4DSTEM sets the amplitude to infinity: no update, an infinite term
                        term[k] = zeroFarFieldPixelError == .reference ? .infinity : measured*measured; factor[k] = 0
                    }
                    else { term[k] = (measured-amplitude)*(measured-amplitude); factor[k] = measured/amplitude - 1 }
                }
                for s in 0..<states {
                    let (gr, gi, weight, hr, hi) = (at.objectRe(s), at.objectIm(s), at.weight(s), at.probeRe(s), at.probeIm(s))
                    for k in 0..<n { hr[k] *= factor[k]; hi[k] *= factor[k] }
                    fft.transform(real: hr, imaginary: hi, inverse: true, scratch: at.scratch)
                    sums.patches.forEachPixel(slot: slot) { k, j in
                        let s0 = gr[k], s1 = gi[k], e0 = hr[k], e1 = hi[k]
                        gr[k] = s0*e0+s1*e1; gi[k] = s0*e1-s1*e0
                        weight[k] = s0*s0+s1*s1
                        hr[k] = or[j]*e0+oi[j]*e1; hi[k] = or[j]*e1-oi[j]*e0
                    }
                }
                sums.patches.forEachPixel(slot: slot) { k, j in at.objectIntensity[k] = or[j]*or[j]+oi[j]*oi[j] }
            }
            applyObjectUpdate(&or, &oi, plane: 0, sums, step: stepSize, m: m)
            for j in or.indices { threshold(&or[j], &oi[j], pure: purePhaseObject) }
            if !fixProbe {
                let maximum = sums.objectIntensity.maximum
                for s in 0..<states { for k in 0..<n {
                    let w = stepSize * updateNormalization(sums.objectIntensity.pointer[k], maximum, m)
                    pr[s*n+k] += w*sums.probeRe.pointer[s*n+k]; pi[s*n+k] += w*sums.probeIm.pointer[s*n+k]
                } }
                if fixProbeCenterOfMass,
                   let com = probeCenterOfMass(Array(pr[0..<n]), Array(pi[0..<n]), rows: probes.rows, columns: probes.columns) {
                    for s in 0..<states {
                        var re = Array(pr[s*n..<(s+1)*n]), im = Array(pi[s*n..<(s+1)*n])
                        fourierShift(&re, &im, fft, row: -com.row, column: -com.column)
                        pr.replaceSubrange(s*n..<(s+1)*n, with: re); pi.replaceSubrange(s*n..<(s+1)*n, with: im)
                    }
                }
                if fixProbeAperture {
                    var re = Array(pr[0..<n]), im = Array(pi[0..<n])
                    apertureConstraint(&re, &im, fft, aperture: initialAperture)
                    pr.replaceSubrange(0..<n, with: re); pi.replaceSubrange(0..<n, with: im)
                }
                if constrainProbeAmplitude { for s in 0..<states {
                    var re = Array(pr[s*n..<(s+1)*n]), im = Array(pi[s*n..<(s+1)*n])
                    amplitudeConstraint(&re, &im, rows: probes.rows, columns: probes.columns,
                                        radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth)
                    pr.replaceSubrange(s*n..<(s+1)*n, with: re); pi.replaceSubrange(s*n..<(s+1)*n, with: im)
                } }
            }
            // py4DSTEM does not gate the support mask or the orthogonalisation on fix_probe
            if let mask = probeSupportMask { for s in 0..<states {
                var re = Array(pr[s*n..<(s+1)*n]), im = Array(pi[s*n..<(s+1)*n])
                supportConstraint(&re, &im, mask: mask)
                pr.replaceSubrange(s*n..<(s+1)*n, with: re); pi.replaceSubrange(s*n..<(s+1)*n, with: im)
            } }
            // (orthogonalisation follows)
            // py4DSTEM does not gate the orthogonalisation on fix_probe: a fixed probe stack is still rotated into
            // its orthogonal, intensity-ordered basis.
            if orthogonalizeProbes && states > 1 { (pr, pi) = orthogonalized(pr, pi, states: states, n: n) }
            errors.append(error/intensity)
            progress?(iteration + 1, iterations)
        }
        return try Result(object: PtychographyArray(rows: object.rows, columns: object.columns, real: or, imaginary: oi),
                          probes: PtychographyStack(count: states, rows: probes.rows, columns: probes.columns, real: pr, imaginary: pi),
                          errors: errors)
    }

    /// py4DSTEM `_probe_orthogonalization_constraint`: the states become the eigenvectors of their Gram matrix
    /// `G[i][j] = sum conj(p_i) p_j`, `new_i = sum_j V[j][i] p_j`, ordered by decreasing intensity.
    public static func orthogonalize(_ probes: PtychographyStack) throws -> PtychographyStack {
        let (re, im) = orthogonalized(probes.real, probes.imaginary, states: probes.count, n: probes.rows * probes.columns)
        return try PtychographyStack(count: probes.count, rows: probes.rows, columns: probes.columns, real: re, imaginary: im)
    }

    /// The starting states of py4DSTEM's `_initialize_probe` for `count` probes: state 0 is `first`; each further
    /// state is the previous one times a random linear phase ramp per axis, `exp(-2 pi i (u - 1/2) fftfreq(n))`, with `u`
    /// drawn row ramp first from NumPy's legacy `RandomState(seed)` (`np.random.seed(seed)`; `np.random.rand()`).
    /// The caller scales `first` to the mean diffraction intensity (see ``PtychographyPreparation``).
    public static func initialProbes(from first: PtychographyArray, count: Int, seed: UInt32) throws -> PtychographyStack {
        guard count > 0, count < 4096 else { throw PtychographyError.invalidInput }
        let n = first.rows * first.columns
        var re = first.real, im = first.imaginary
        var generator = NumPyRandomState(seed: seed)
        var cur = first
        for _ in 1..<max(count, 1) {
            let u = generator.random(), v = generator.random()
            var nr = [Double](repeating: 0, count: n), ni = nr
            for r in 0..<first.rows {
                let pr = -2 * Double.pi * (u - 0.5) * frequency(r, first.rows)
                for c in 0..<first.columns {
                    let phase = pr - 2 * Double.pi * (v - 0.5) * frequency(c, first.columns)
                    let k = r*first.columns+c
                    let a = cos(phase), b = sin(phase)
                    nr[k] = cur.real[k]*a - cur.imaginary[k]*b; ni[k] = cur.real[k]*b + cur.imaginary[k]*a
                }
            }
            re += nr; im += ni
            cur = try PtychographyArray(rows: first.rows, columns: first.columns, real: nr, imaginary: ni)
        }
        return try PtychographyStack(count: count, rows: first.rows, columns: first.columns, real: re, imaginary: im)
    }
}

private func orthogonalized(_ pr: [Double], _ pi: [Double], states: Int, n: Int) -> ([Double], [Double]) {
    var gr = [[Double]](repeating: [Double](repeating: 0, count: states), count: states), gi = gr
    for i in 0..<states { for j in i..<states {
        var sr = 0.0, si = 0.0
        for k in 0..<n {
            let a = pr[i*n+k], b = pi[i*n+k], c = pr[j*n+k], d = pi[j*n+k]
            sr += a*c + b*d; si += a*d - b*c            // conj(p_i) p_j
        }
        gr[i][j] = sr; gi[i][j] = si
        gr[j][i] = sr; gi[j][i] = -si
    } }
    for i in 0..<states { gi[i][i] = 0 }
    let (values, vr, vi) = hermitianEigen(gr, gi)
    var outR = [Double](repeating: 0, count: states*n), outI = outR
    // new_i = sum_j V[j][i] p_j
    for i in 0..<states { for j in 0..<states {
        let a = vr[j][i], b = vi[j][i]
        for k in 0..<n {
            outR[i*n+k] += a*pr[j*n+k] - b*pi[j*n+k]; outI[i*n+k] += a*pi[j*n+k] + b*pr[j*n+k]
        }
    } }
    // intensities are the eigenvalues; sort descending, stable for equal values (NumPy: argsort ascending then reversed)
    let order = (0..<states).sorted { values[$0] != values[$1] ? values[$0] > values[$1] : $0 > $1 }
    var sortedR = outR, sortedI = outI
    for (target, source) in order.enumerated() {
        sortedR.replaceSubrange(target*n..<(target+1)*n, with: outR[source*n..<(source+1)*n])
        sortedI.replaceSubrange(target*n..<(target+1)*n, with: outI[source*n..<(source+1)*n])
    }
    return (sortedR, sortedI)
}

/// Eigenvalues and eigenvectors (columns) of a small Hermitian matrix by cyclic complex Jacobi rotations.
private func hermitianEigen(_ ar: [[Double]], _ ai: [[Double]]) -> (values: [Double], vr: [[Double]], vi: [[Double]]) {
    let n = ar.count
    var a = ar, b = ai
    var vr = (0..<n).map { i in (0..<n).map { $0 == i ? 1.0 : 0.0 } }, vi = ar.map { _ in [Double](repeating: 0, count: n) }
    var scale = 0.0
    for i in 0..<n { for j in 0..<n { scale += a[i][j]*a[i][j] + b[i][j]*b[i][j] } }
    scale = scale.squareRoot()
    for _ in 0..<100 {
        var off = 0.0
        for i in 0..<n { for j in 0..<n where i != j { off += a[i][j]*a[i][j] + b[i][j]*b[i][j] } }
        if off.squareRoot() <= 1e-15 * scale || scale == 0 { break }
        for p in 0..<n-1 { for q in p+1..<n {
            let r = hypot(a[p][q], b[p][q])
            if r <= 1e-300 { continue }
            let phi = atan2(b[p][q], a[p][q])
            let theta = (a[q][q] - a[p][p]) / (2 * r)
            let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta*theta + 1).squareRoot())
            let c = 1 / (t*t + 1).squareRoot(), s = t * c
            // U = D P with P the real rotation and D = diag(1, e^{-i phi}):
            // U[p][p] = c, U[p][q] = s, U[q][p] = -s e^{-i phi}, U[q][q] = c e^{-i phi}
            let upp = (c, 0.0), upq = (s, 0.0)
            let uqp = (-s * cos(phi), s * sin(phi)), uqq = (c * cos(phi), -c * sin(phi))
            func mul(_ x: (Double, Double), _ y: (Double, Double)) -> (Double, Double) { (x.0*y.0 - x.1*y.1, x.0*y.1 + x.1*y.0) }
            // columns update  X <- X U  (for A and V)
            func rightMultiply(_ xr: inout [[Double]], _ xi: inout [[Double]]) {
                for row in 0..<n {
                    let xp = (xr[row][p], xi[row][p]), xq = (xr[row][q], xi[row][q])
                    let np = mul(xp, upp), np2 = mul(xq, uqp)
                    let nq = mul(xp, upq), nq2 = mul(xq, uqq)
                    xr[row][p] = np.0 + np2.0; xi[row][p] = np.1 + np2.1
                    xr[row][q] = nq.0 + nq2.0; xi[row][q] = nq.1 + nq2.1
                }
            }
            rightMultiply(&a, &b)
            rightMultiply(&vr, &vi)
            // rows update  A <- U^H A : new row p = conj(Upp) A[p] + conj(Uqp) A[q]; row q = conj(Upq) A[p] + conj(Uqq) A[q]
            let cpp = (upp.0, -upp.1), cqp = (uqp.0, -uqp.1), cpq = (upq.0, -upq.1), cqq = (uqq.0, -uqq.1)
            for col in 0..<n {
                let xp = (a[p][col], b[p][col]), xq = (a[q][col], b[q][col])
                let rp1 = mul(cpp, xp), rp2 = mul(cqp, xq), rq1 = mul(cpq, xp), rq2 = mul(cqq, xq)
                a[p][col] = rp1.0 + rp2.0; b[p][col] = rp1.1 + rp2.1
                a[q][col] = rq1.0 + rq2.0; b[q][col] = rq1.1 + rq2.1
            }
            a[p][q] = 0; b[p][q] = 0; a[q][p] = 0; b[q][p] = 0
        } }
    }
    return ((0..<n).map { a[$0][$0] }, vr, vi)
}

/// NumPy's legacy `RandomState`: MT19937 seeded as `np.random.seed(int)` and `random_sample()` of 53 bits.
struct NumPyRandomState {
    private var state = [UInt32](repeating: 0, count: 624)
    private var index = 624
    init(seed: UInt32) {
        state[0] = seed
        for i in 1..<624 { state[i] = 1812433253 &* (state[i-1] ^ (state[i-1] >> 30)) &+ UInt32(i) }
    }
    private mutating func generate() {
        for i in 0..<624 {
            let y = (state[i] & 0x80000000) | (state[(i+1) % 624] & 0x7fffffff)
            var next = state[(i+397) % 624] ^ (y >> 1)
            if y & 1 != 0 { next ^= 0x9908b0df }
            state[i] = next
        }
        index = 0
    }
    private mutating func next32() -> UInt32 {
        if index >= 624 { generate() }
        var y = state[index]; index += 1
        y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >> 18
        return y
    }
    mutating func random() -> Double {
        let a = Double(next32() >> 5), b = Double(next32() >> 6)
        return (a * 67108864.0 + b) / 9007199254740992.0
    }
}

// MARK: - multislice

/// CPU full-batch multislice ptychography after py4DSTEM's `MultislicePtychography`: a stack of thin complex object
/// slices separated by Fresnel propagation, one probe, fixed positions, Double.
public enum MultislicePtychography {
    /// Object slices, probe and per-iteration normalised errors.
    public struct Result: Sendable {
        /// Reconstructed object slices, entrance first.
        public let object: PtychographyStack
        /// Reconstructed corner-centred probe.
        public let probe: PtychographyArray
        /// Per-iteration normalised squared amplitude residual measured before each update.
        public let errors: [Double]
    }

    /// Fresnel propagators between consecutive slices (py4DSTEM `_precompute_propagator_arrays`):
    /// `exp(-i pi lambda dz (kx^2 + ky^2))` with `k = fftfreq(n, d)`; one per entry of `sliceThicknesses` (Å).
    public static func propagators(rows: Int, columns: Int, rowSampling: Double, columnSampling: Double, wavelength: Double,
                                   sliceThicknesses: [Double]) throws -> PtychographyStack {
        guard rows > 1, columns > 1, rowSampling.isFinite, rowSampling > 0, columnSampling.isFinite, columnSampling > 0,
              wavelength.isFinite, wavelength > 0, !sliceThicknesses.isEmpty, sliceThicknesses.allSatisfy(\.isFinite) else {
            throw PtychographyError.invalidInput
        }
        let count = try checkedMapCount("The propagators", rows: rows, columns: columns,
                                        elementBytes: 2 * MemoryLayout<Double>.stride)
        guard let total = checkedProduct(count, sliceThicknesses.count) else { throw PtychographyError.invalidInput }
        try MemoryCapExceeded.check("The propagators of \(sliceThicknesses.count) slices", count: total,
                                    elementBytes: 2 * MemoryLayout<Double>.stride, cap: MemoryCapExceeded.defaultCap())
        var re = [Double](), im = [Double]()
        for dz in sliceThicknesses {
            for r in 0..<rows { for c in 0..<columns {
                let kr = frequency(r, rows) / rowSampling, kc = frequency(c, columns) / columnSampling
                let phase = -Double.pi * wavelength * dz * (kr*kr + kc*kc)
                re.append(cos(phase)); im.append(sin(phase))
            } }
        }
        return try PtychographyStack(count: sliceThicknesses.count, rows: rows, columns: columns, real: re, imaginary: im)
    }

    /// Reconstructs from corner-centred amplitudes `[position][row][column]` through `object.count` slices;
    /// `sliceThicknesses` has `object.count - 1` entries (Å), `wavelength` and the samplings are in Å.
    ///
    /// Gradient descent as py4DSTEM: forward through the slices with a propagation between each, amplitude replacement at
    /// the detector, then back through them. Each slice is updated with its own probe-intensity normalisation, the probe
    /// with slice 0's object intensity. After each iteration: `identicalSlices` replaces every slice by their mean
    /// (`identical_slices`), then the amplitude cap or unit amplitude (`purePhaseObject`) applies to all slices; then the
    /// probe constraints as in ``SingleslicePtychography`` (which also describes `errorNormalization`). Tilted propagators, the z-regularisation filter and TV denoising
    /// are absent.
    ///
    /// The positions are transformed on every core, a batch at a time (at most four per core; the buffers take at most 256 MB, unless a
    /// single position needs more), and added up in scan order: the result does not depend on the number of cores. `isCancelled` is
    /// asked before each batch and throws `CancellationError`; `progress` receives `(completedIterations, iterations)` after each
    /// iteration, as in ``SingleslicePtychography``.
    public static func reconstruct(amplitudes: [Double], positions: [PtychographyPosition],
                                   object: PtychographyStack, probe: PtychographyArray, sliceThicknesses: [Double],
                                   wavelength: Double, rowSampling: Double, columnSampling: Double,
                                   iterations: Int = 8, stepSize: Double = 0.5, normalizationMinimum: Double = 1,
                                   fixProbe: Bool = false, purePhaseObject: Bool = false, identicalSlices: Bool = false,
                                   fixProbeCenterOfMass: Bool = false, constrainProbeAmplitude: Bool = false,
                                   probeAmplitudeRelativeRadius: Double = 0.5,
                                   probeAmplitudeRelativeWidth: Double = 0.05, fixProbeAperture: Bool = false,
                                   probeSupportMask: [Bool]? = nil,
                                   errorNormalization: PtychographyErrorNormalization = .suppliedAmplitudeEnergy,
                                   isCancelled: (() -> Bool)? = nil,
                                   progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> Result {
        let n = probe.real.count, count = positions.count, slices = object.count, plane = object.rows * object.columns
        guard commonInputsAreValid(amplitudes: amplitudes, positions: positions, probeCount: n, iterations: iterations,
                                   stepSize: stepSize, normalizationMinimum: normalizationMinimum,
                                   radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth),
              object.rows >= probe.rows, object.columns >= probe.columns,
              sliceThicknesses.count == slices - 1,
              probeSupportMask == nil || probeSupportMask!.count == n else { throw PtychographyError.invalidInput }
        guard let intensity = errorNormalization.divisor(amplitudes: amplitudes, positionCount: count) else {
            throw PtychographyError.invalidInput
        }
        let props = try propagators(rows: probe.rows, columns: probe.columns, rowSampling: rowSampling,
                                    columnSampling: columnSampling, wavelength: wavelength,
                                    sliceThicknesses: sliceThicknesses.isEmpty ? [0] : sliceThicknesses)
        let rows = probe.rows, columns = probe.columns, fft = FFT2D(rows: rows, columns: columns)
        var or = object.real, oi = object.imaginary, pr = probe.real, pi = probe.imaginary
        var errors = [Double]()
        let m = normalizationMinimum
        let initialAperture = fixProbeAperture ? fourierAmplitude(probe.real, probe.imaginary, fft) : []

        /// The wave (`re`, `im`) through the free space after slice `s`, or back.
        @Sendable func propagate(_ re: UnsafeMutablePointer<Double>, _ im: UnsafeMutablePointer<Double>, slice s: Int, conjugate: Bool,
                                 scratch: UnsafeMutablePointer<Double>) {
            fft.transform(real: re, imaginary: im, inverse: false, scratch: scratch)
            for k in 0..<n {
                let a = props.real[s*n+k], b = conjugate ? -props.imaginary[s*n+k] : props.imaginary[s*n+k]
                let x = re[k], y = im[k]
                re[k] = x*a - y*b; im[k] = x*b + y*a
            }
            fft.transform(real: re, imaginary: im, inverse: true, scratch: scratch)
        }

        let sums = LayeredSums(positions: count, layers: slices, planes: slices, probes: 1, rows: rows, columns: columns,
                               objectRows: object.rows, objectColumns: object.columns, scratch: fft.usesDFT)
        defer { sums.free() }
        let rowFrequency = (0..<rows).map { frequency($0, rows) }, columnFrequency = (0..<columns).map { frequency($0, columns) }
        for iteration in 0..<iterations {
            var spectrumRe = pr, spectrumIm = pi
            fft.transform(&spectrumRe, &spectrumIm, inverse: false)
            let spectrum = [(re: spectrumRe, im: spectrumIm)]
            let error = try sums.iterate(object: (or, oi), check: { try checkCancelled(isCancelled) }) { pattern, slot, at, or, oi in
                let centre = nearestPixel(positions[pattern])
                sums.patches.set(slot: slot, row: centre.row, column: centre.column)
                // forward: the wave entering each slice, where that slice's terms will go; `fr`, `fi` is the running wave
                let fr = at.probeRe(0), fi = at.probeIm(0), term = at.error
                multiplyRamp(spectrum, rowFrequency, columnFrequency, centre.rowFraction, centre.columnFraction) { _ in (fr, fi) }
                fft.transform(real: fr, imaginary: fi, inverse: true, scratch: at.scratch)
                for s in 0..<slices {
                    let wr = at.objectRe(s), wi = at.objectIm(s)
                    sums.patches.forEachPixel(slot: slot) { k, j in
                        let a = fr[k], b = fi[k], c = or[s*plane+j], d = oi[s*plane+j]
                        wr[k] = a; wi[k] = b
                        fr[k] = a*c-b*d; fi[k] = a*d+b*c
                    }
                    if s + 1 < slices { propagate(fr, fi, slice: s, conjugate: false, scratch: at.scratch) }
                }
                // detector
                fft.transform(real: fr, imaginary: fi, inverse: false, scratch: at.scratch)
                for k in 0..<n {
                    let magnitude = hypot(fr[k], fi[k]), measured = amplitudes[pattern*n+k]
                    term[k] = (measured-magnitude)*(measured-magnitude)
                    let angle = atan2(fi[k], fr[k])
                    fr[k] = measured*cos(angle)-fr[k]; fi[k] = measured*sin(angle)-fi[k]
                }
                fft.transform(real: fr, imaginary: fi, inverse: true, scratch: at.scratch)
                // backward
                for s in stride(from: slices-1, through: 0, by: -1) {
                    let gr = at.objectRe(s), gi = at.objectIm(s), weight = at.weight(s)
                    sums.patches.forEachPixel(slot: slot) { k, j in
                        let w0 = gr[k], w1 = gi[k], a = fr[k], b = fi[k], c = or[s*plane+j], d = oi[s*plane+j]
                        gr[k] = w0*a+w1*b; gi[k] = w0*b-w1*a
                        weight[k] = w0*w0+w1*w1
                        fr[k] = a*c + b*d; fi[k] = b*c - a*d            // exit *= conj(object patch)
                    }
                    if s > 0 { propagate(fr, fi, slice: s-1, conjugate: true, scratch: at.scratch) }
                }
                sums.patches.forEachPixel(slot: slot) { k, j in at.objectIntensity[k] = or[j]*or[j]+oi[j]*oi[j] }
            }
            for s in 0..<slices { applyObjectUpdate(&or, &oi, plane: s, sums, step: stepSize, m: m) }
            if !fixProbe {
                let maximum = sums.objectIntensity.maximum
                for k in 0..<n {
                    let w = stepSize * updateNormalization(sums.objectIntensity.pointer[k], maximum, m)
                    pr[k] += w*sums.probeRe.pointer[k]; pi[k] += w*sums.probeIm.pointer[k]
                }
            }
            if identicalSlices {
                for j in 0..<plane {
                    var sr = 0.0, si = 0.0
                    for s in 0..<slices { sr += or[s*plane+j]; si += oi[s*plane+j] }
                    for s in 0..<slices { or[s*plane+j] = sr/Double(slices); oi[s*plane+j] = si/Double(slices) }
                }
            }
            for j in or.indices { threshold(&or[j], &oi[j], pure: purePhaseObject) }
            if !fixProbe {
                if fixProbeCenterOfMass { centerOfMassConstraint(&pr, &pi, fft) }
                if fixProbeAperture { apertureConstraint(&pr, &pi, fft, aperture: initialAperture) }
                if constrainProbeAmplitude {
                    amplitudeConstraint(&pr, &pi, rows: probe.rows, columns: probe.columns,
                                        radius: probeAmplitudeRelativeRadius, width: probeAmplitudeRelativeWidth)
                }
            }
            if let mask = probeSupportMask { supportConstraint(&pr, &pi, mask: mask) }     // not gated on fix_probe (py4DSTEM)
            errors.append(error/intensity)
            progress?(iteration + 1, iterations)
        }
        return try Result(object: PtychographyStack(count: slices, rows: object.rows, columns: object.columns, real: or, imaginary: oi),
                          probe: PtychographyArray(rows: probe.rows, columns: probe.columns, real: pr, imaginary: pi),
                          errors: errors)
    }
}
