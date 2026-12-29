import CuboCore
import Foundation

/// Products of ``ParallaxReconstruction/reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)-(ParallaxStreamedPreprocessingResult,_,_,_,_,_)``,
/// held in Float32: half the memory of ``ParallaxReconstructionResult``.
///
/// Image stacks are flat as in ``ParallaxStreamedPreprocessingResult``: image `b` occupies
/// `b * rows * columns ..< (b + 1) * rows * columns`.
public struct ParallaxStreamedReconstructionResult: Sendable {
    /// Padded image rows.
    public let rows: Int
    /// Padded image columns.
    public let columns: Int
    /// Aligned, windowed bright-field images (py4DSTEM `_stack_BF_shifted`), `[bf][rows][columns]`.
    public let alignedStack: [Float]
    /// Shifted real-space masks (py4DSTEM `_stack_mask`), `[bf][rows][columns]`.
    public let stackMask: [Float]
    /// Accumulated per-image shifts after median centering (py4DSTEM `_xy_shifts`), in padded-image pixels.
    public let shifts: [ParallaxShift]
    /// Reconstructed aligned bright-field image (py4DSTEM `recon_BF`).
    public let image: [Float]
    /// Mean of the shifted masks (py4DSTEM `_recon_mask`).
    public let mask: [Float]
    /// Normalized error after each alignment bin (py4DSTEM `error_iterations`), those of a continued result first.
    public let errors: [Double]
    /// The bins that were run, one for each error.
    public let binValues: [Double]

    /// Creates a result from its parts, for instance one that was saved. A call that continues it checks that the parts fit.
    public init(rows: Int, columns: Int, alignedStack: [Float], stackMask: [Float], shifts: [ParallaxShift], image: [Float], mask: [Float],
                errors: [Double], binValues: [Double]) {
        self.rows = rows; self.columns = columns; self.alignedStack = alignedStack; self.stackMask = stackMask
        self.shifts = shifts; self.image = image; self.mask = mask; self.errors = errors; self.binValues = binValues
    }
}

extension ParallaxReconstruction {
    /// Aligns a stack that was preprocessed in Float32 and keeps it, its masks and the image in Float32, as py4DSTEM does. The images are
    /// shifted in Float32 (``ParallaxFourierShifter/shiftedSingle(_:by:)``); the correlations, the shifts and every sum are Double.
    ///
    /// The schedule, the options, `previous`, `isCancelled` and `progress` are those of the Double call. `memoryLimit` counts what this
    /// one makes beside `input` and `previous`: two Float32 values for each padded pixel of each image.
    public static func reconstruct(_ input: ParallaxStreamedPreprocessingResult,
        options: ParallaxReconstructionOptions = .init(), continuing previous: ParallaxStreamedReconstructionResult? = nil,
        memoryLimit: Int = .max, isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxStreamedReconstructionResult {
        let bins = try checkedSchedule(input, options: options, previous: previous, memoryLimit: memoryLimit)
        var state = try start(input, options: options, previous: previous)
        try run(&state, bins: bins, isCancelled: isCancelled, progress: progress)
        return ParallaxStreamedReconstructionResult(state)
    }

    /// Runs the next bin of the schedule on a Float32 stack and returns the result so far, or nil when `previous` has been through all of
    /// it, as the Double call does.
    public static func reconstructNextBin(_ input: ParallaxStreamedPreprocessingResult,
        options: ParallaxReconstructionOptions = .init(), previous: ParallaxStreamedReconstructionResult?,
        memoryLimit: Int = .max, isCancelled: (() -> Bool)? = nil,
        progress: ((_ completed: Int, _ total: Int) -> Void)? = nil) throws -> ParallaxStreamedReconstructionResult? {
        let bins = try checkedSchedule(input, options: options, previous: previous, memoryLimit: memoryLimit)
        guard let bin = try nextBin(bins, after: previous?.binValues) else { return nil }
        var state = try start(input, options: options, previous: previous)
        try state.align(bin: bin, isCancelled: isCancelled, step: progress)
        return ParallaxStreamedReconstructionResult(state)
    }

    /// Both structs can be made by a caller, so nothing about their sizes is taken for granted.
    private static func checkedSchedule(_ input: ParallaxStreamedPreprocessingResult, options: ParallaxReconstructionOptions,
                                        previous: ParallaxStreamedReconstructionResult?, memoryLimit: Int) throws -> [Double] {
        let n = input.detectorIndices.count
        let (count, tooManyPixels) = input.rows.multipliedReportingOverflow(by: input.columns)
        let (total, tooManyValues) = count.multipliedReportingOverflow(by: n)
        guard !tooManyPixels, !tooManyValues, input.rows >= 3, input.columns >= 3, n >= 1, input.stack.count == total,
              input.scanRows >= 1, input.scanColumns >= 1, input.scanRows <= input.rows, input.scanColumns <= input.columns,
              input.window.count == input.scanRows * input.scanColumns else { throw ParallaxError.invalidInput }
        if let previous {
            guard previous.rows == input.rows, previous.columns == input.columns, previous.alignedStack.count == total,
                  previous.stackMask.count == total, previous.shifts.count == n, previous.image.count == count, previous.mask.count == count,
                  previous.errors.count == previous.binValues.count else { throw ParallaxError.invalidInput }
        }
        return try checkedSchedule(images: n, rows: input.rows, columns: input.columns, detectorIndices: input.detectorIndices,
            reciprocalVectors: input.reciprocalVectors, options: options, bytesPerValue: MemoryLayout<Float>.stride, memoryLimit: memoryLimit)
    }

    private static func start(_ input: ParallaxStreamedPreprocessingResult, options: ParallaxReconstructionOptions,
                              previous: ParallaxStreamedReconstructionResult?) throws -> ParallaxBinAlignment<ParallaxSingleStack> {
        let n = input.detectorIndices.count, rows = input.rows, columns = input.columns
        guard input.stack.allSatisfy(\.isFinite), input.window.allSatisfy(\.isFinite) else { throw ParallaxError.nonfiniteValues }
        if let previous {
            guard previous.alignedStack.allSatisfy(\.isFinite), previous.stackMask.allSatisfy(\.isFinite), previous.image.allSatisfy(\.isFinite),
                  previous.shifts.allSatisfy({ $0.row.isFinite && $0.column.isFinite }) else { throw ParallaxError.nonfiniteValues }
        }
        let stackMean = input.stack.reduce(0.0) { $0 + Double($1) } / Double(input.stack.count)
        let maskSum = input.window.reduce(0.0) { $0 + Double($1) } * Double(n)
        var masks = ParallaxSingleStack(previous?.stackMask ?? [], count: n)
        if previous == nil {
            var window = [Float](repeating: 0, count: rows * columns)
            let top = (rows - input.scanRows) / 2, left = (columns - input.scanColumns) / 2
            for y in 0..<input.scanRows { for x in 0..<input.scanColumns {
                window[(top + y) * columns + left + x] = input.window[y * input.scanColumns + x]
            } }
            masks = ParallaxSingleStack(repeating: window, count: n)
        }
        return try state(rows: rows, columns: columns, detectorIndices: input.detectorIndices, reciprocalVectors: input.reciprocalVectors,
            options: options, stackMean: stackMean, maskSum: maskSum,
            stack: ParallaxSingleStack(previous?.alignedStack ?? input.stack, count: n), masks: masks,
            previous: previous.map { ($0.shifts, $0.image, $0.mask, $0.errors, $0.binValues) })
    }
}

extension ParallaxStreamedReconstructionResult {
    init(_ state: ParallaxBinAlignment<ParallaxSingleStack>) {
        self.init(rows: state.rows, columns: state.columns, alignedStack: state.stack.values, stackMask: state.masks.values,
                  shifts: state.shifts, image: state.image, mask: state.mask, errors: state.errors, binValues: state.bins)
    }
}
