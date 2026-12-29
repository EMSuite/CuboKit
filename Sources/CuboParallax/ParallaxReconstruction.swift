import Foundation
import CuboCore

/// What to do when the bin schedule is empty (the maximum bin is 1, so no binning is possible).
public enum ParallaxEmptyScheduleBehavior: Sendable {
    /// py4DSTEM: with `numIterAtMinBin > 1` its `bin_vals[-1]` raises `IndexError`, which becomes
    /// `ParallaxError.invalidInput`; with `numIterAtMinBin <= 1` the schedule is empty and nothing is aligned.
    case py4DSTEM
    /// The source application: one pass at the minimum bin.
    case singlePassAtMinimumBin
}

/// What to do when the mean image of a group or the reference is constant up to rounding, so that no translation can be told from another.
/// py4DSTEM gets NaN there at most image sizes, a shift of rounding noise at the others.
public enum ParallaxFlatCorrelationBehavior: Sendable {
    /// Throws `ParallaxAlignmentError.degenerateCorrelation`.
    case refused
    /// The source application: the group contributes a zero update to the fit of the shifts, which may still move it with the others.
    case zeroShift
}

/// Options of ``ParallaxReconstruction/reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)-(ParallaxPreprocessingResult,_,_,_,_,_)``, named and defaulted as in py4DSTEM's
/// `Parallax.reconstruct`.
public struct ParallaxReconstructionOptions: Sendable {
    /// Largest alignment bin; `nil` uses the bright-field diameter in detector pixels. Larger values are clipped to it.
    public var maxAlignmentBin: Int? = nil
    /// Smallest alignment bin.
    public var minAlignmentBin = 1
    /// Passes at the smallest bin (the last bin is repeated `numIterAtMinBin - 1` times).
    public var numIterAtMinBin = 2
    /// Explicit schedule, clipped to `1...maxAlignmentBin`; `nil` builds `2^k` from the coarsest down.
    public var alignmentBinValues: [Double]? = nil
    /// `true` rounds `offset / bin` instead of `offset / bin + 0.5`.
    public var centeredAlignmentBins = false
    /// Matrix-DFT upsampling factor of each correlation, 3...64.
    public var crossCorrelationUpsampleFactor = 8
    /// Bernstein degrees (rows, columns), each 0...8, of the shift basis used when `regularizeShifts` is true.
    public var regularizerMatrixSize: (rows: Int, columns: Int) = (1, 1)
    /// Constrain the per-image shifts to the Bernstein basis instead of the linear reciprocal-vector basis.
    public var regularizeShifts = false
    /// Update the reference in a spiral from the centre as each subset is aligned.
    public var runningAverage = true
    /// Empty-schedule behaviour; py4DSTEM's by default.
    public var emptySchedule = ParallaxEmptyScheduleBehavior.py4DSTEM
    /// What a group without an identifiable shift does; refused by default.
    public var flatCorrelation = ParallaxFlatCorrelationBehavior.refused
    /// Creates py4DSTEM's defaults.
    public init() {}
}

/// Products of ``ParallaxReconstruction/reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)-(ParallaxPreprocessingResult,_,_,_,_,_)``.
public struct ParallaxReconstructionResult: Sendable {
    /// Padded image rows.
    public let rows: Int
    /// Padded image columns.
    public let columns: Int
    /// Aligned, windowed bright-field images (py4DSTEM `_stack_BF_shifted`), one per detector pixel.
    public let alignedStack: [[Double]]
    /// Shifted real-space masks (py4DSTEM `_stack_mask`), one per detector pixel.
    public let stackMask: [[Double]]
    /// Accumulated per-image shifts after median centering (py4DSTEM `_xy_shifts`), in padded-image pixels.
    /// Apply them to the preprocessing result's `unshiftedStack` for subpixel upsampling.
    public let shifts: [ParallaxShift]
    /// Reconstructed aligned bright-field image (py4DSTEM `recon_BF`).
    public let image: [Double]
    /// Mean of the shifted masks (py4DSTEM `_recon_mask`).
    public let mask: [Double]
    /// Normalized error after each alignment bin (py4DSTEM `error_iterations`), those of a continued result first.
    public let errors: [Double]
    /// The bins that were run, one for each error.
    public let binValues: [Double]
}

/// Port of py4DSTEM's `Parallax.reconstruct`: coarse-to-fine alignment of the bright-field stack.
///
/// For each bin, detector pixels are grouped by `round(offset / bin (+ 0.5))`, groups are visited from the
/// centre outward, each group's mean image is correlated against the reference with the matrix-DFT upsampled
/// peak, the per-image shifts are projected on the shift basis (least squares), the stack and masks are
/// Fourier-shifted, the shifts are median-centred by an integer roll, and the reconstruction and its error are
/// updated. The correlation, the matrix-DFT refinement and the Fourier shifts are those of ``ParallaxAlignment``.
public enum ParallaxReconstruction: Sendable {
    /// The bin schedule `reconstruct` would run for these detector pixels.
    public static func binSchedule(detectorIndices: [[Int]],
        options: ParallaxReconstructionOptions = .init()) throws -> [Double] {
        let index = -(1 << 29)...(1 << 29)          // the squares of an offset from the median, at most 2^30, add up within Int
        guard !detectorIndices.isEmpty,
              detectorIndices.allSatisfy({ $0.count == 2 && index.contains($0[0]) && index.contains($0[1]) }),
              options.numIterAtMinBin <= 1 << 20,
              options.minAlignmentBin >= 1, (options.maxAlignmentBin ?? 1) >= 1 else { throw ParallaxError.invalidInput }
        let rowValues = detectorIndices.map { $0[0] }, columnValues = detectorIndices.map { $0[1] }
        let diameter = max(rowValues.max()! - rowValues.min()!, columnValues.max()! - columnValues.min()!) + 1
        let maxBin = options.maxAlignmentBin.map { min(diameter, $0) } ?? diameter
        if let values = options.alignmentBinValues {
            guard !values.isEmpty, values.allSatisfy(\.isFinite) else { throw ParallaxError.invalidInput }
            return values.map { min(max($0, 1), Double(maxBin)) }
        }
        // The same log ratio as NumPy; exact powers of two are the only place the ceiling is sensitive.
        let lowest = Int((log(Double(options.minAlignmentBin)) / log(2.0)).rounded(.up))
        let highest = Int((log(Double(maxBin)) / log(2.0)).rounded(.up))
        var bins = lowest < highest ? (lowest..<highest).reversed().map { pow(2.0, Double($0)) } : []
        if options.numIterAtMinBin > 1 {
            if let last = bins.last {
                bins += [Double](repeating: last, count: options.numIterAtMinBin - 1)
            } else if options.emptySchedule == .py4DSTEM {
                throw ParallaxError.invalidInput
            }
        }
        if bins.isEmpty, options.emptySchedule == .singlePassAtMinimumBin { bins = [Double(options.minAlignmentBin)] }
        return bins
    }

    /// Aligns the preprocessed stack, starting from `Parallax.preprocess` with no initial aberrations, or goes on from `previous`.
    ///
    /// Input and output are Double; py4DSTEM runs float32. Subset order within equal radius is lexicographic (a stable sort). The
    /// images are shifted on every core, on fewer where the finished images waiting would pass 256 MB; the bits are the same on any number.
    ///
    /// With `previous`, a result for the same `input`, this is py4DSTEM's `reset=False`: the whole schedule of `options` runs again
    /// from the aligned stack, masks, shifts and image of `previous`, and the errors and bins are added to its own. Nil starts afresh
    /// (`reset=True`). ``reconstructNextBin(_:options:previous:memoryLimit:isCancelled:progress:)-(ParallaxPreprocessingResult,_,_,_,_,_)`` runs one schedule a bin at a time.
    ///
    /// `isCancelled` is polled at every group and image step and throws `CancellationError` when it returns true;
    /// `progress` receives `(completed, total)` after each alignment bin (one iteration of the coarse-to-fine schedule).
    ///
    /// The aligned images and their masks, two Doubles for each padded pixel of each image beside `input` and `previous`, may take
    /// `memoryLimit` bytes; without one nothing is refused. More throws `stackTooLarge`. The work space comes on top: up to 256 MB of finished
    /// images (at least one image with its mask) and the Fourier transforms of one image for each core.
    public static func reconstruct(_ input: ParallaxPreprocessingResult,
        options: ParallaxReconstructionOptions = .init(), continuing previous: ParallaxReconstructionResult? = nil,
        memoryLimit: Int = .max, isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxReconstructionResult {
        let bins = try checkedSchedule(input, options: options, previous: previous, memoryLimit: memoryLimit)
        var state = try start(input, options: options, previous: previous)
        try run(&state, bins: bins, isCancelled: isCancelled, progress: progress)
        return ParallaxReconstructionResult(state)
    }

    /// Runs the next bin of the schedule and returns the result so far, or nil when `previous` has been through all of it. The first call
    /// returns nil when the schedule is empty, as with `numIterAtMinBin` 1 or less where the largest bin does not exceed the smallest;
    /// `emptySchedule` says what to do then.
    ///
    /// Start with `previous: nil` and hand each result to the next call: after the last bin the result has the bits
    /// ``reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)-(ParallaxPreprocessingResult,_,_,_,_,_)`` returns for the same `input` and `options`. Between two calls
    /// the image can be shown, and a call that is cancelled or fails leaves `previous` as it was.
    ///
    /// ```swift
    /// var result: ParallaxReconstructionResult?
    /// while let next = try ParallaxReconstruction.reconstructNextBin(prepared, options: options, previous: result) {
    ///     result = next
    /// }
    /// ```
    ///
    /// `previous` must have run the first bins of this very schedule, else `ParallaxError.invalidInput`. `isCancelled` and
    /// `memoryLimit` are those of `reconstruct`. `progress` receives `(completed, total)` within the bin: over the groups that are
    /// correlated, then the images that are shifted.
    public static func reconstructNextBin(_ input: ParallaxPreprocessingResult,
        options: ParallaxReconstructionOptions = .init(), previous: ParallaxReconstructionResult?,
        memoryLimit: Int = .max, isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxReconstructionResult? {
        let bins = try checkedSchedule(input, options: options, previous: previous, memoryLimit: memoryLimit)
        guard let bin = try nextBin(bins, after: previous?.binValues) else { return nil }
        var state = try start(input, options: options, previous: previous)
        try state.align(bin: bin, isCancelled: isCancelled, step: progress)
        return ParallaxReconstructionResult(state)
    }

    // MARK: - private

    /// The schedule, after the checks that need no arithmetic on the images.
    private static func checkedSchedule(_ input: ParallaxPreprocessingResult, options: ParallaxReconstructionOptions,
                                        previous: ParallaxReconstructionResult?, memoryLimit: Int) throws -> [Double] {
        let n = input.stack.count, count = input.rows * input.columns
        guard input.stack.allSatisfy({ $0.count == count }), input.paddedWindow.count == count else { throw ParallaxError.invalidInput }
        if let previous {
            guard previous.rows == input.rows, previous.columns == input.columns, previous.alignedStack.count == n,
                  previous.stackMask.count == n, previous.shifts.count == n else { throw ParallaxError.invalidInput }
        }
        return try checkedSchedule(images: n, rows: input.rows, columns: input.columns, detectorIndices: input.detectorIndices,
            reciprocalVectors: input.reciprocalVectors, options: options, bytesPerValue: MemoryLayout<Double>.stride, memoryLimit: memoryLimit)
    }

    /// The state before the first bin, or the one `previous` was left in.
    private static func start(_ input: ParallaxPreprocessingResult, options: ParallaxReconstructionOptions,
                              previous: ParallaxReconstructionResult?) throws -> ParallaxBinAlignment<ParallaxDoubleStack> {
        guard input.stack.allSatisfy({ $0.allSatisfy(\.isFinite) }), input.paddedWindow.allSatisfy(\.isFinite)
        else { throw ParallaxError.nonfiniteValues }
        let n = input.stack.count, count = input.rows * input.columns
        let stackMean = input.stack.reduce(0.0) { $0 + $1.reduce(0, +) } / Double(n * count)
        let maskSum = input.window.reduce(0, +) * Double(n)
        let stack = ParallaxDoubleStack(previous?.alignedStack ?? input.stack)
        let masks = previous.map { ParallaxDoubleStack($0.stackMask) } ?? .init(repeating: input.paddedWindow, count: n)
        return try state(rows: input.rows, columns: input.columns, detectorIndices: input.detectorIndices, reciprocalVectors: input.reciprocalVectors,
            options: options, stackMean: stackMean, maskSum: maskSum, stack: stack, masks: masks,
            previous: previous.map { ($0.shifts, $0.image, $0.mask, $0.errors, $0.binValues) })
    }

    /// The checks both precisions share, then the schedule.
    static func checkedSchedule(images n: Int, rows: Int, columns: Int, detectorIndices: [[Int]], reciprocalVectors: [ParallaxShift],
                                options: ParallaxReconstructionOptions, bytesPerValue: Int, memoryLimit: Int) throws -> [Double] {
        guard rows >= 3, columns >= 3, n >= 1, detectorIndices.count == n, reciprocalVectors.count == n,
              (3...64).contains(options.crossCorrelationUpsampleFactor),
              (0...8).contains(options.regularizerMatrixSize.rows), (0...8).contains(options.regularizerMatrixSize.columns)
        else { throw ParallaxError.invalidInput }
        let made = 2 * n * rows * columns * bytesPerValue   // the input's stack holds half of it, so the product fits an `Int`
        guard made <= memoryLimit else { throw ParallaxError.stackTooLarge(bytes: made, limit: memoryLimit) }
        return try binSchedule(detectorIndices: detectorIndices, options: options)
    }

    /// The bin after those already run, nil after the last.
    static func nextBin(_ bins: [Double], after completed: [Double]?) throws -> Double? {
        let completed = completed ?? []
        guard bins.starts(with: completed) else { throw ParallaxError.invalidInput }
        return completed.count < bins.count ? bins[completed.count] : nil
    }

    static func state<Stack: ParallaxImageStack>(rows: Int, columns: Int, detectorIndices: [[Int]], reciprocalVectors: [ParallaxShift],
        options: ParallaxReconstructionOptions, stackMean: Double, maskSum: Double, stack: Stack, masks: Stack,
        previous: (shifts: [ParallaxShift], image: [Stack.Element], mask: [Stack.Element], errors: [Double], bins: [Double])?
    ) throws -> ParallaxBinAlignment<Stack> {
        guard stackMean.isFinite, stackMean != 0, maskSum.isFinite, maskSum > 0 else { throw ParallaxError.degenerateData }
        let basis = try shiftBasis(reciprocalVectors, options: options)
        let shifts = previous?.shifts ?? [ParallaxShift](repeating: ParallaxShift(row: 0, column: 0), count: stack.count)
        let (image, mask) = previous.map { ($0.image, $0.mask) }
            ?? ParallaxBinAlignment.estimate(stack: stack, masks: masks, count: rows * columns, stackMean: stackMean)
        return ParallaxBinAlignment(rows: rows, columns: columns, detectorIndices: detectorIndices, basis: basis, options: options,
            stackMean: stackMean, maskSum: maskSum, shifter: try ParallaxFourierShifter(rows: rows, columns: columns),
            stack: stack, masks: masks, shifts: shifts, image: image, mask: mask, errors: previous?.errors ?? [], bins: previous?.bins ?? [])
    }

    static func run<Stack: ParallaxImageStack>(_ state: inout ParallaxBinAlignment<Stack>, bins: [Double], isCancelled: (() -> Bool)?,
                                               progress: ((_ completed: Int, _ total: Int) -> Void)?) throws {
        for (index, bin) in bins.enumerated() {
            try state.align(bin: bin, isCancelled: isCancelled)
            progress?(index + 1, bins.count)
        }
    }

    /// Columns of the shift basis: the reciprocal vectors, or the Bernstein tensor basis on `[0, 1]^2`.
    private static func shiftBasis(_ vectors: [ParallaxShift], options: ParallaxReconstructionOptions) throws -> [[Double]] {
        guard vectors.allSatisfy({ $0.row.isFinite && $0.column.isFinite }) else { throw ParallaxError.nonfiniteValues }
        guard options.regularizeShifts else { return [vectors.map(\.row), vectors.map(\.column)] }
        let maximum = vectors.map { hypot($0.row, $0.column) }.max() ?? 0
        guard maximum > 0 else { throw ParallaxError.degenerateData }
        let u = vectors.map { $0.row * 0.5 / maximum + 0.5 }, v = vectors.map { $0.column * 0.5 / maximum + 0.5 }
        let (degreeRow, degreeColumn) = options.regularizerMatrixSize
        func choose(_ n: Int, _ k: Int) -> Double { (0..<k).reduce(1.0) { $0 * Double(n - $1) / Double($1 + 1) } }
        var columns: [[Double]] = []
        for i in 0...degreeRow {
            for j in 0...degreeColumn {
                columns.append(vectors.indices.map { p in
                    choose(degreeRow, i) * pow(u[p], Double(i)) * pow(1 - u[p], Double(degreeRow - i))
                        * choose(degreeColumn, j) * pow(v[p], Double(j)) * pow(1 - v[p], Double(degreeColumn - j))
                })
            }
        }
        return columns
    }
}

extension ParallaxReconstructionResult {
    init(_ state: ParallaxBinAlignment<ParallaxDoubleStack>) {
        self.init(rows: state.rows, columns: state.columns, alignedStack: state.stack.images, stackMask: state.masks.images,
                  shifts: state.shifts, image: state.image, mask: state.mask, errors: state.errors, binValues: state.bins)
    }
}

// MARK: - End to end

/// Kernel-density upsampling and position correction after the alignment.
public struct ParallaxSubpixelOptions: Sendable {
    /// Upsampling factor; `nil` uses the reference's heuristic from the bright-field and dark-field limits.
    public var factor: Double? = nil
    /// Gaussian kernel bandwidth in non-upsampled pixels.
    public var sigmaPixels = 0.125
    /// Lanczos deposition order; `nil` deposits bilinearly.
    public var lanczosOrder: Int? = nil
    /// Divide the upsampled spectrum by the pixel sinc.
    public var lowpass = false
    /// Iterative probe-position correction after the first estimate; `nil` skips it.
    public var positionCorrection: ParallaxPositionCorrectionOptions? = nil
    /// Creates py4DSTEM's defaults.
    public init() {}
}

/// Options of ``ParallaxReconstruction/process(_:shape:reciprocalSampling:scanSampling:energyEV:options:memoryLimit:isCancelled:progress:)``.
public struct ParallaxProcessingOptions: Sendable {
    /// Bright-field threshold relative to the mean pattern's maximum.
    public var threshold = 0.8
    /// Edge-blend width in scan pixels.
    public var edgeBlend = 16.0
    /// Total padding added to the scan rows.
    public var paddingRows = 32
    /// Total padding added to the scan columns.
    public var paddingColumns = 32
    /// Detector mask replacing threshold selection.
    public var detectorMask: [Bool]? = nil
    /// Which stack is kept for subpixel upsampling.
    public var retention = ParallaxStackRetention.windowed
    /// Alignment options.
    public var reconstruction = ParallaxReconstructionOptions()
    /// Subpixel upsampling; `nil` stops after the alignment.
    public var subpixel: ParallaxSubpixelOptions? = nil
    /// Creates py4DSTEM's defaults (no subpixel stage).
    public init() {}
}

/// Every product of the end-to-end call.
public struct ParallaxProcessingResult: Sendable {
    /// Calibrated, normalized stack.
    public let preprocessing: ParallaxPreprocessingResult
    /// Aligned stack, shifts and reconstruction.
    public let reconstruction: ParallaxReconstructionResult
    /// Wavelength in angstroms used for the probe angles.
    public let wavelength: Double
    /// Bright-field and dark-field limits and the factor that was used; `nil` without a subpixel stage.
    public let limits: ParallaxUpsampleLimits?
    /// The upsampled image (with the corrected positions when requested); `nil` without a subpixel stage.
    public let subpixel: ParallaxSubpixelResult?
    /// Position-correction offsets and scores; `nil` unless requested.
    public let positionCorrection: ParallaxPositionCorrectionResult?
}

extension ParallaxReconstruction {
    /// Runs ``ParallaxPreprocessing/prepare(_:shape:reciprocalSampling:energyEV:threshold:edgeBlend:paddingRows:paddingColumns:detectorMask:retention:memoryLimit:)``,
    /// ``reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)-(ParallaxPreprocessingResult,_,_,_,_,_)`` and, if requested, the kernel-density upsampling with its position correction,
    /// chaining the individual public steps unchanged. `reciprocalSampling` is inverse angstroms per detector pixel and
    /// `scanSampling` angstroms per scan pixel; the upsampling limits use the row components as py4DSTEM does.
    /// Aberration fitting and correction and depth sectioning stay separate calls on the returned result.
    ///
    /// `isCancelled` is polled throughout and throws `CancellationError` when it returns true. `progress` receives
    /// `(completed, total)` over the alignment bins followed by the position-correction iterations, if requested.
    ///
    /// `memoryLimit` is the most bytes the result may take: the padded stacks, the aligned images and their masks throw
    /// `stackTooLarge` when they need more together, and the upsampled image `MemoryCapExceeded` when it needs more than they leave.
    /// `values` and the work space of a step come on top. Nil keeps the defaults of the steps: all of the physical memory for the
    /// padded stacks, half of it for the upsampled image, no limit between them.
    public static func process(_ values: [Double], shape: CubeShape, reciprocalSampling: ParallaxShift,
        scanSampling: ParallaxShift, energyEV: Double,
        options: ParallaxProcessingOptions = .init(), memoryLimit: Int? = nil,
        isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxProcessingResult {
        try parallaxCheckCancelled(isCancelled)
        let stackLimit = memoryLimit ?? Int(clamping: ProcessInfo.processInfo.physicalMemory)
        let preprocessing = try ParallaxPreprocessing.prepare(values, shape: shape, reciprocalSampling: reciprocalSampling,
            energyEV: energyEV, threshold: options.threshold, edgeBlend: options.edgeBlend,
            paddingRows: options.paddingRows, paddingColumns: options.paddingColumns,
            detectorMask: options.detectorMask, retention: options.retention, memoryLimit: stackLimit)
        // The stacks are all in the result, so they stay beside the upsampled image.
        let stacks = (options.retention == .unwindowed ? 4 : 3) * preprocessing.stack.count
            * preprocessing.rows * preprocessing.columns * MemoryLayout<Double>.stride
        if let memoryLimit, stacks > memoryLimit { throw ParallaxError.stackTooLarge(bytes: stacks, limit: memoryLimit) }
        let imageLimit = memoryLimit.map { $0 - stacks } ?? MemoryCapExceeded.defaultCap()
        let binCount = try binSchedule(detectorIndices: preprocessing.detectorIndices, options: options.reconstruction).count
        let iterations = options.subpixel?.positionCorrection?.iterations ?? 0
        let total = binCount + iterations
        let reconstruction = try reconstruct(preprocessing, options: options.reconstruction, isCancelled: isCancelled,
            progress: progress.map { report in { done, _ in report(done, total) } })
        try parallaxCheckCancelled(isCancelled)
        let wavelength = try ParallaxPreprocessing.electronWavelength(energyEV: energyEV)
        guard let subpixel = options.subpixel else {
            return ParallaxProcessingResult(preprocessing: preprocessing, reconstruction: reconstruction,
                wavelength: wavelength, limits: nil, subpixel: nil, positionCorrection: nil)
        }
        guard scanSampling.row.isFinite, scanSampling.column.isFinite, scanSampling.row > 0, scanSampling.column > 0
        else { throw ParallaxError.invalidInput }
        let maximumVector = preprocessing.reciprocalVectors.map { hypot($0.row, $0.column) }.max() ?? 0
        let limits = try ParallaxSubpixel.upsampleLimits(scanSampling: scanSampling.row, maxReciprocalVector: maximumVector,
            reciprocalSampling: reciprocalSampling.row, detectorRows: shape.detectorRows, requested: subpixel.factor)
        let image: ParallaxSubpixelResult
        var correction: ParallaxPositionCorrectionResult?
        if let positions = subpixel.positionCorrection {
            let result = try ParallaxSubpixel.correctPositions(images: preprocessing.unshiftedStack,
                rows: preprocessing.rows, columns: preprocessing.columns, shifts: reconstruction.shifts,
                window: preprocessing.paddedWindow, scanSampling: scanSampling, factor: limits.factor,
                sigmaPixels: subpixel.sigmaPixels, lanczosOrder: subpixel.lanczosOrder, lowpass: subpixel.lowpass,
                options: positions, memoryLimit: imageLimit, isCancelled: isCancelled,
                progress: progress.map { report in { done, _ in report(binCount + done, total) } })
            correction = result
            image = result.image
        } else {
            image = try ParallaxSubpixel.kernelDensity(images: preprocessing.unshiftedStack,
                rows: preprocessing.rows, columns: preprocessing.columns, shifts: reconstruction.shifts,
                factor: limits.factor, sigmaPixels: subpixel.sigmaPixels, lanczosOrder: subpixel.lanczosOrder,
                lowpass: subpixel.lowpass, memoryLimit: imageLimit)
        }
        return ParallaxProcessingResult(preprocessing: preprocessing, reconstruction: reconstruction,
            wavelength: wavelength, limits: limits, subpixel: image, positionCorrection: correction)
    }
}
