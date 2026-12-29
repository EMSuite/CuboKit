import CuboCore
import Foundation
import Testing
@testable import CuboParallax

// Going on from an earlier reconstruction, one bin or a whole schedule at a time, and the same alignment held in Float32 (CuboKit#71, #101).
// Fixture: Tests/CuboParallaxTests/Fixtures/continue.json, from tools/parallax/continue_pins.py (py4DSTEM 0.14.19, float32).

private typealias Pins = ParallaxReconstructTests

@Suite struct ParallaxContinueTests {
    private struct Continued: Decodable {
        let `case`: String
        let steps: [Pins.Options]
        let bins, shifts, image, mask, errors, stackNorms: [Double]
        let maskSum: Double
        let rolled: Rolled
    }

    private struct Rolled: Decodable {
        let scan, padding, roll: [Int]
        let stride: Int
        let edgeBlend: Double
        let bins, shifts, image, mask, errors, stackNorms: [Double]
        let maskSum: Double
    }

    /// A result of either precision, in Double.
    private struct Numbers {
        let bins, shifts, errors, stackNorms: [Double]
        var image, mask: [Double]
        let maskSum: Double
        init(_ r: ParallaxReconstructionResult) {
            bins = r.binValues; shifts = r.shifts.flatMap { [$0.row, $0.column] }; image = r.image; mask = r.mask; errors = r.errors
            stackNorms = r.alignedStack.map { image -> Double in sqrt(image.reduce(0.0) { (sum: Double, v: Double) in sum + v * v }) }
            maskSum = r.stackMask.joined().reduce(0, +)
        }
        init(_ r: ParallaxStreamedReconstructionResult) {
            let count = r.rows * r.columns
            bins = r.binValues; shifts = r.shifts.flatMap { [$0.row, $0.column] }; image = r.image.map(Double.init); mask = r.mask.map(Double.init)
            errors = r.errors
            stackNorms = r.shifts.indices.map { i -> Double in
                let image = r.alignedStack[i * count ..< (i + 1) * count]
                return sqrt(image.reduce(0.0) { (sum: Double, v: Float) in sum + Double(v) * Double(v) })
            }
            maskSum = r.stackMask.reduce(0.0) { (sum: Double, v: Float) in sum + Double(v) }
        }
    }

    private static func single(_ c: Pins.Case) async throws -> ParallaxStreamedPreprocessingResult {
        try await ParallaxPreprocessing.prepare(source: MemoryCube(shape: CubeShape(c.scan + c.detector), values: c.cube.map { Float($0) }),
            reciprocalSampling: .init(row: c.reciprocalSampling, column: c.reciprocalSampling), energyEV: 200000,
            threshold: c.threshold, edgeBlend: c.edgeBlend, paddingRows: c.padding[0], paddingColumns: c.padding[1])
    }

    /// The tolerances of `pinnedReconstruction`, for both precisions: the reference is float32 itself. `pixels` is the one of image, mask and stack.
    private func compare(_ n: Numbers, bins: [Double], shifts: [Double], image: [Double], mask: [Double], errors: [Double], stackNorms: [Double],
                         maskSum: Double, pixels: Double = Pins.imageTolerance, _ name: String) {
        let gaps = [Pins.gap(n.shifts, shifts) / Pins.shiftTolerance, Pins.gap(n.image, image) / pixels,
                    Pins.gap(n.mask, mask) / pixels, Pins.gap(n.errors, errors) / Pins.errorTolerance,
                    Pins.gap(n.stackNorms, stackNorms) / pixels, abs(n.maskSum - maskSum) / maskSum / pixels]
        print("reconstruct \(name): shifts, image, mask, errors, norms, mask sum as shares of their tolerances \(gaps)")
        #expect(n.bins == bins, "\(name)")
        #expect(gaps.allSatisfy { $0 < 1 }, "\(name) \(gaps)")
    }

    @Test func pinnedReconstructionInFloat32() async throws {
        for c in try Pins.pin().cases {
            let r = try ParallaxReconstruction.reconstruct(try await Self.single(c), options: c.options.swift)
            compare(Numbers(r), bins: c.bins, shifts: c.shifts, image: c.image, mask: c.mask, errors: c.errors, stackNorms: c.stackNorms,
                    maskSum: c.maskSum, "\(c.name) in Float32")
            if let stack = c.stack { #expect(Pins.gap(r.alignedStack.map(Double.init), stack) < Pins.imageTolerance, "\(c.name)") }
        }
    }

    /// The Float32 call places the edge window in the padded frame itself: with an odd padding the smaller half comes first, as in Double.
    @Test func oddPadding() async throws {
        let c = try #require(try Pins.pin().cases.first), sampling = ParallaxShift(row: c.reciprocalSampling, column: c.reciprocalSampling)
        for (rows, columns) in [(3, 5), (5, 4), (1, 1), (0, 0)] {
            let shape = try CubeShape(c.scan + c.detector)
            let double = try ParallaxPreprocessing.prepare(c.cube, shape: shape, reciprocalSampling: sampling, energyEV: 200000, threshold: c.threshold,
                                                           edgeBlend: c.edgeBlend, paddingRows: rows, paddingColumns: columns)
            let single = try await ParallaxPreprocessing.prepare(source: MemoryCube(shape: shape, values: c.cube.map { Float($0) }), reciprocalSampling: sampling,
                energyEV: 200000, threshold: c.threshold, edgeBlend: c.edgeBlend, paddingRows: rows, paddingColumns: columns)
            let a = Numbers(try ParallaxReconstruction.reconstruct(double)), b = Numbers(try ParallaxReconstruction.reconstruct(single))
            compare(b, bins: a.bins, shifts: a.shifts, image: a.image, mask: a.mask, errors: a.errors, stackNorms: a.stackNorms, maskSum: a.maskSum,
                    "padding \(rows) and \(columns) in Float32 against Double")
        }
    }

    /// Two calls with different options: the second starts from the first one's stack, masks, shifts and image and adds to its errors.
    @Test func continuingMatchesPy4DSTEM() async throws {
        let p = try JSONDecoder().decode(Continued.self, from: Data(contentsOf: #require(parallaxFixture("continue"))))
        let c = try #require(try Pins.pin().cases.first { $0.name == p.case })
        let double = try Pins.prepared(c), single = try await Self.single(c)
        var a: ParallaxReconstructionResult?, b: ParallaxStreamedReconstructionResult?
        for step in p.steps {
            a = try ParallaxReconstruction.reconstruct(double, options: step.swift, continuing: a)
            b = try ParallaxReconstruction.reconstruct(single, options: step.swift, continuing: b)
        }
        for (n, name) in [(Numbers(try #require(a)), "continued"), (Numbers(try #require(b)), "continued in Float32")] {
            compare(n, bins: p.bins, shifts: p.shifts, image: p.image, mask: p.mask, errors: p.errors, stackNorms: p.stackNorms, maskSum: p.maskSum, name)
        }
    }

    /// Images large enough to be split over the cores, and shifts whose median is not zero: the image is rolled by whole pixels between two
    /// calls, so the second one moves every image after it and rolls the stack, the masks and the shifts back.
    /// 49 goes through Bluestein's transform, whose rounding in Float32 adds about 2e-7 to the image with every bin. After eight bins the
    /// Float32 pixels are held to 1e-5, the tolerance of one `shiftedSingle`.
    @Test func aRolledImageMatchesPy4DSTEM() async throws {
        let p = try JSONDecoder().decode(Continued.self, from: Data(contentsOf: #require(parallaxFixture("continue")))).rolled
        let rows = p.scan[0], columns = p.scan[1]
        func wrap(_ v: Int, _ n: Int) -> Int { ((v % n) + n) % n }
        var state = 7
        let noise = (0..<rows * columns).map { _ -> Int in state = (state * 1_664_525 + 1_013_904_223) % (1 << 32); return state >> 16 }
        var smooth = [Double](repeating: 0, count: rows * columns)
        for r in 0..<rows { for c in 0..<columns {
            var sum = 0
            for a in -1...1 { for b in -1...1 { sum += noise[wrap(r - a, rows) * columns + wrap(c - b, columns)] } }
            smooth[r * columns + c] = 1 + Double(sum) / Double(1 << 20)
        } }
        var cube = [Double](repeating: 1.0 / 128, count: rows * columns * 36)
        for a in -2...2 { for b in -2...2 where a * a + b * b <= 4 {
            for r in 0..<rows { for c in 0..<columns {
                cube[(r * columns + c) * 36 + (a + 2) * 6 + b + 2] = smooth[wrap(r - a, rows) * columns + wrap(c - 2 * b, columns)]
            } }
        } }
        let shape = try CubeShape([rows, columns, 6, 6]), sampling = ParallaxShift(row: 0.08, column: 0.08)
        let double = try ParallaxPreprocessing.prepare(cube, shape: shape, reciprocalSampling: sampling, energyEV: 200000, threshold: 0.5,
                                                       edgeBlend: p.edgeBlend, paddingRows: p.padding[0], paddingColumns: p.padding[1])
        let single = try await ParallaxPreprocessing.prepare(source: MemoryCube(shape: shape, values: cube.map { Float($0) }), reciprocalSampling: sampling,
            energyEV: 200000, threshold: 0.5, edgeBlend: p.edgeBlend, paddingRows: p.padding[0], paddingColumns: p.padding[1])
        func rolled<T>(_ image: [T]) -> [T] {
            image.indices.map { i -> T in
                let r: Int = wrap(i / double.columns - p.roll[0], double.rows), c: Int = wrap(i % double.columns - p.roll[1], double.columns)
                return image[r * double.columns + c]
            }
        }
        var second = ParallaxReconstructionOptions()
        second.regularizeShifts = true
        let a = try ParallaxReconstruction.reconstruct(double)
        let b = try ParallaxReconstruction.reconstruct(single)
        let a2 = try ParallaxReconstruction.reconstruct(double, options: second, continuing: .init(rows: a.rows, columns: a.columns, alignedStack: a.alignedStack,
            stackMask: a.stackMask, shifts: a.shifts, image: rolled(a.image), mask: a.mask, errors: a.errors, binValues: a.binValues))
        let b2 = try ParallaxReconstruction.reconstruct(single, options: second, continuing: .init(rows: b.rows, columns: b.columns, alignedStack: b.alignedStack,
            stackMask: b.stackMask, shifts: b.shifts, image: rolled(b.image), mask: b.mask, errors: b.errors, binValues: b.binValues))
        for (all, pixels, name) in [(Numbers(a2), Pins.imageTolerance, "rolled"), (Numbers(b2), 1e-5, "rolled in Float32")] {
            var n = all
            n.image = stride(from: 0, to: n.image.count, by: p.stride).map { n.image[$0] }
            n.mask = stride(from: 0, to: n.mask.count, by: p.stride).map { n.mask[$0] }
            compare(n, bins: p.bins, shifts: p.shifts, image: p.image, mask: p.mask, errors: p.errors, stackNorms: p.stackNorms, maskSum: p.maskSum,
                    pixels: pixels, name)
        }
    }

    /// Every pinned case one bin at a time: the bits of the whole schedule, and nil once it is through.
    @Test func binByBinGivesTheSameBits() async throws {
        for c in try Pins.pin().cases {
            let options = c.options.swift
            let double = try Pins.prepared(c), whole = try ParallaxReconstruction.reconstruct(double, options: options)
            var a: ParallaxReconstructionResult?
            while let next = try ParallaxReconstruction.reconstructNextBin(double, options: options, previous: a) {
                let before = a?.binValues.count ?? 0
                #expect(next.binValues.count == before + 1)
                a = next
            }
            let r = try #require(a)
            #expect(r.binValues == whole.binValues && r.errors == whole.errors && r.shifts == whole.shifts, "\(c.name)")
            #expect(r.image == whole.image && r.mask == whole.mask, "\(c.name)")
            #expect(r.alignedStack == whole.alignedStack && r.stackMask == whole.stackMask, "\(c.name)")

            let single = try await Self.single(c), wholeSingle = try ParallaxReconstruction.reconstruct(single, options: options)
            var b: ParallaxStreamedReconstructionResult?
            while let next = try ParallaxReconstruction.reconstructNextBin(single, options: options, previous: b) { b = next }
            let s = try #require(b)
            #expect(s.binValues == wholeSingle.binValues && s.errors == wholeSingle.errors && s.shifts == wholeSingle.shifts, "\(c.name) in Float32")
            #expect(s.image == wholeSingle.image && s.mask == wholeSingle.mask, "\(c.name) in Float32")
            #expect(s.alignedStack == wholeSingle.alignedStack && s.stackMask == wholeSingle.stackMask, "\(c.name) in Float32")
        }
    }

    @Test func progressAndCancellationWithinABin() throws {
        let c = try #require(try Pins.pin().cases.first), prep = try Pins.prepared(c)
        let first = try #require(try ParallaxReconstruction.reconstructNextBin(prep, previous: nil))
        var calls: [[Int]] = [], polls = 0
        let second = try #require(try ParallaxReconstruction.reconstructNextBin(prep, previous: first, isCancelled: { polls += 1; return false },
                                                                                progress: { calls.append([$0, $1]) }))
        #expect(second.binValues == [2, 1])
        let total = try #require(calls.last?.last)
        #expect(total > prep.detectorIndices.count && calls == (1...total).map { [$0, total] })     // the groups, then the images
        #expect(polls >= total)
        for allowed in [0, 5, polls - 1] {
            var left = allowed
            #expect(throws: CancellationError.self) {
                try ParallaxReconstruction.reconstructNextBin(prep, previous: first, isCancelled: { left -= 1; return left < 0 })
            }
        }
        #expect(try ParallaxReconstruction.reconstructNextBin(prep, previous: first)?.image == second.image)
    }

    @Test func aResultThatDoesNotFitIsRefused() async throws {
        let cases = try Pins.pin().cases, c = cases[0], prep = try Pins.prepared(c), single = try await Self.single(c)
        let one = try #require(try ParallaxReconstruction.reconstructNextBin(prep, previous: nil))
        // Of another schedule, and of another stack.
        var other = ParallaxReconstructionOptions(); other.alignmentBinValues = [1, 1]
        #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstructNextBin(prep, options: other, previous: one) }
        let nonsquare = try #require(cases.first { $0.scan[0] != $0.scan[1] })
        let foreign = try ParallaxReconstruction.reconstruct(try Pins.prepared(nonsquare), options: nonsquare.options.swift)
        #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstruct(prep, continuing: foreign) }
        #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstructNextBin(prep, previous: foreign) }

        // Float32 results have a public initializer, so every part is looked at.
        let good = try #require(try ParallaxReconstruction.reconstructNextBin(single, previous: nil))
        func made(rows: Int? = nil, stack: [Float]? = nil, masks: [Float]? = nil, shifts: [ParallaxShift]? = nil, image: [Float]? = nil,
                  mask: [Float]? = nil, errors: [Double]? = nil) -> ParallaxStreamedReconstructionResult {
            .init(rows: rows ?? good.rows, columns: good.columns, alignedStack: stack ?? good.alignedStack, stackMask: masks ?? good.stackMask,
                  shifts: shifts ?? good.shifts, image: image ?? good.image, mask: mask ?? good.mask, errors: errors ?? good.errors, binValues: good.binValues)
        }
        #expect(try ParallaxReconstruction.reconstructNextBin(single, previous: made())?.binValues == [2, 1])
        for bad in [made(rows: 3), made(stack: []), made(masks: [1]), made(shifts: []), made(image: []), made(mask: []), made(errors: [])] {
            #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstructNextBin(single, previous: bad) }
        }
        func spoiled(_ values: [Float]) -> [Float] { [.nan] + values.dropFirst() }
        let far = [ParallaxShift(row: .infinity, column: 0)] + good.shifts.dropFirst()
        for bad in [made(stack: spoiled(good.alignedStack)), made(masks: spoiled(good.stackMask)), made(shifts: far), made(image: spoiled(good.image))] {
            #expect(throws: ParallaxError.nonfiniteValues) { try ParallaxReconstruction.reconstructNextBin(single, previous: bad) }
        }
    }

    @Test func aFloat32StackThatDoesNotFitIsRefused() async throws {
        let good = try await Self.single(try #require(try Pins.pin().cases.first))
        func made(rows: Int? = nil, columns: Int? = nil, scanRows: Int? = nil, window: [Float]? = nil, stack: [Float]? = nil) -> ParallaxStreamedPreprocessingResult {
            .init(rows: rows ?? good.rows, columns: columns ?? good.columns, scanRows: scanRows ?? good.scanRows, scanColumns: good.scanColumns,
                  detectorMask: good.detectorMask, detectorIndices: good.detectorIndices, reciprocalVectors: good.reciprocalVectors,
                  probeAnglesMrad: good.probeAnglesMrad, window: window ?? good.window, stack: stack ?? good.stack, unshiftedStack: good.unshiftedStack,
                  incoherentImage: good.incoherentImage, initialError: good.initialError)
        }
        for bad in [made(rows: .max), made(rows: -good.rows, columns: -good.columns), made(rows: 1), made(scanRows: good.rows + 1), made(scanRows: 0),
                    made(window: []), made(stack: [])] {
            #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstruct(bad) }
        }
        // Indices whose offsets from the median have squares past what an `Int` holds.
        let far = 1 << 30, ones = [Float](repeating: 1, count: 9)
        let apart = ParallaxStreamedPreprocessingResult(rows: 3, columns: 3, scanRows: 3, scanColumns: 3, detectorMask: [],
            detectorIndices: [[-far, -far], [-far, -far], [far, far]], reciprocalVectors: [.init(row: 0, column: 0), .init(row: 0, column: 1), .init(row: 1, column: 0)],
            probeAnglesMrad: [], window: ones, stack: ones + ones + ones, unshiftedStack: [], incoherentImage: [], initialError: 0)
        var oneBin = ParallaxReconstructionOptions()
        oneBin.alignmentBinValues = [1]
        #expect(throws: ParallaxError.invalidInput) { try ParallaxReconstruction.reconstruct(apart, options: oneBin) }
        #expect(throws: ParallaxError.nonfiniteValues) { try ParallaxReconstruction.reconstruct(made(stack: [.nan] + good.stack.dropFirst())) }
        #expect(throws: ParallaxError.degenerateData) { try ParallaxReconstruction.reconstruct(made(window: good.window.map { _ in 0 })) }
    }

    /// Half the bytes of the Double call, counted before anything is made.
    @Test func memoryLimit() async throws {
        let c = try #require(try Pins.pin().cases.first), prep = try Pins.prepared(c), single = try await Self.single(c)
        let first = try #require(try ParallaxReconstruction.reconstructNextBin(prep, previous: nil))
        let bytes = 2 * prep.stack.count * prep.rows * prep.columns * 4
        #expect(try ParallaxReconstruction.reconstruct(single, memoryLimit: bytes).errors.count == 3)
        #expect(throws: ParallaxError.stackTooLarge(bytes: bytes, limit: bytes - 1)) { try ParallaxReconstruction.reconstruct(single, memoryLimit: bytes - 1) }
        #expect(throws: ParallaxError.stackTooLarge(bytes: bytes, limit: 0)) { try ParallaxReconstruction.reconstructNextBin(single, previous: nil, memoryLimit: 0) }
        #expect(throws: ParallaxError.stackTooLarge(bytes: 2 * bytes, limit: bytes)) {
            try ParallaxReconstruction.reconstructNextBin(prep, previous: first, memoryLimit: bytes)
        }
    }

    /// Five images of a cross, one of them constant: its group has no shift of its own. Refused by default, also where the constant leaves
    /// rounding noise in its correlation (as any value but zero does at these lengths); with `.zeroShift` it adds a zero update to the fit.
    @Test(arguments: [0, 0.123, 0.7, 1])
    func flatCorrelation(blank: Double) async throws {
        let rows = 9, columns = 11, offsets = [(0, 0), (-2, 0), (0, -2), (0, 2), (2, 0)]
        let base = (0..<rows * columns).map { p -> Double in
            let y = Double(p / columns), x = Double(p % columns)
            let wave: Double = 0.3 * sin(0.7 * y) * cos(1.1 * x), grain: Double = 0.1 * sin(Double(p * p))
            return 1 + wave + grain
        }
        let stack = offsets.indices.map { $0 == 4 ? [Double](repeating: blank, count: base.count) : base }
        let vectors = offsets.map { (offset: (Int, Int)) -> ParallaxShift in ParallaxShift(row: Double(offset.0), column: Double(offset.1)) }
        let prep = ParallaxPreprocessingResult(rows: rows, columns: columns, detectorIndices: offsets.map { [$0.0 + 2, $0.1 + 2] },
            reciprocalVectors: vectors, probeAngles: vectors,
            window: [Double](repeating: 1, count: base.count), stack: stack, unshiftedStack: stack, incoherentImage: base, initialError: 0,
            scanRows: rows, scanColumns: columns, paddedWindow: [Double](repeating: 1, count: base.count))
        var options = ParallaxReconstructionOptions()
        options.alignmentBinValues = [1]
        #expect(options.flatCorrelation == .refused)
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) { try ParallaxReconstruction.reconstruct(prep, options: options) }
        options.flatCorrelation = .zeroShift
        let r = try ParallaxReconstruction.reconstruct(prep, options: options)
        #expect(r.shifts.allSatisfy { abs($0.row) < 1e-6 && abs($0.column) < 1e-6 })
        #expect(r.alignedStack[4].allSatisfy { abs($0 - blank) < 1e-12 })
        #expect(zip(r.alignedStack[0], base).allSatisfy { abs($0 - $1) < 1e-6 })
        // Again on its own result, whose constant image has been through the Fourier shifts.
        #expect(try ParallaxReconstruction.reconstruct(prep, options: options, continuing: r).errors.count == 2)
        options.flatCorrelation = .refused
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) { try ParallaxReconstruction.reconstruct(prep, options: options, continuing: r) }

        let single = ParallaxStreamedPreprocessingResult(rows: rows, columns: columns, scanRows: rows, scanColumns: columns,
            detectorMask: [], detectorIndices: prep.detectorIndices, reciprocalVectors: vectors, probeAnglesMrad: [],
            window: [Float](repeating: 1, count: base.count), stack: stack.joined().map { Float($0) }, unshiftedStack: [], incoherentImage: [], initialError: 0)
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) { try ParallaxReconstruction.reconstruct(single, options: options) }
        options.flatCorrelation = .zeroShift
        let s = try ParallaxReconstruction.reconstruct(single, options: options)
        #expect(s.shifts.allSatisfy { abs($0.row) < 1e-5 && abs($0.column) < 1e-5 })
        options.flatCorrelation = .refused
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) { try ParallaxReconstruction.reconstruct(single, options: options, continuing: s) }
    }

    /// Real contrast far below that of any measurement still counts, in both precisions, and a constant first group, which leaves a
    /// constant reference to the second, only moves the common origin.
    @Test func weakContrastAndAConstantFirstGroup() throws {
        let rows = 9, columns = 11, count = 99
        func value(_ r: Int, _ c: Int) -> Double {
            let y = Double((r + rows) % rows), x = Double((c + columns) % columns)
            let wave: Double = 0.3 * sin(0.7 * y) * cos(1.1 * x), grain: Double = 0.1 * sin(y * y * 3 + x * x)
            return wave + grain
        }
        func prepared(_ offsets: [(Int, Int)], contrast: Double, blank: Int?) -> ParallaxPreprocessingResult {
            let stack = offsets.indices.map { i -> [Double] in
                (0..<count).map { p -> Double in i == blank ? 1 : 1 + contrast * value(p / columns + offsets[i].0, p % columns + offsets[i].1) }
            }
            let vectors = offsets.map { (offset: (Int, Int)) -> ParallaxShift in ParallaxShift(row: Double(offset.0), column: Double(offset.1)) }
            let ones = [Double](repeating: 1, count: count)
            return ParallaxPreprocessingResult(rows: rows, columns: columns, detectorIndices: offsets.map { [$0.0 + 2, $0.1 + 2] },
                reciprocalVectors: vectors, probeAngles: vectors, window: ones, stack: stack, unshiftedStack: stack, incoherentImage: stack[0], initialError: 0,
                scanRows: rows, scanColumns: columns, paddedWindow: ones)
        }
        func inFloat(_ r: ParallaxPreprocessingResult) -> ParallaxStreamedPreprocessingResult {
            .init(rows: rows, columns: columns, scanRows: rows, scanColumns: columns, detectorMask: [], detectorIndices: r.detectorIndices,
                  reciprocalVectors: r.reciprocalVectors, probeAnglesMrad: [], window: r.window.map { Float($0) }, stack: r.stack.joined().map { Float($0) },
                  unshiftedStack: [], incoherentImage: [], initialError: 0)
        }
        var options = ParallaxReconstructionOptions()
        options.alignmentBinValues = [1]; options.centeredAlignmentBins = true
        let cross = [(0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)]
        let strong = try ParallaxReconstruction.reconstruct(prepared(cross, contrast: 1, blank: nil), options: options)
        #expect(strong.shifts.contains { abs($0.row) > 0.5 })
        let weak = prepared(cross, contrast: 2e-4, blank: nil)
        for shifts in [try ParallaxReconstruction.reconstruct(weak, options: options).shifts, try ParallaxReconstruction.reconstruct(inFloat(weak), options: options).shifts] {
            #expect(zip(shifts, strong.shifts).allSatisfy { abs($0.row - $1.row) < 0.02 && abs($0.column - $1.column) < 0.02 })
        }
        let blank = prepared(cross, contrast: 1, blank: 0)       // the centre comes first
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) { try ParallaxReconstruction.reconstruct(blank, options: options) }
        // Alone the image is the reference of a correlation that is flat, whatever moves against it.
        options.runningAverage = false
        let flatReference = ParallaxStreamedReconstructionResult(rows: rows, columns: columns, alignedStack: inFloat(weak).stack,
            stackMask: [Float](repeating: 1, count: 5 * count), shifts: strong.shifts, image: [Float](repeating: 0.7, count: count),
            mask: [Float](repeating: 1, count: count), errors: [0], binValues: [1])
        #expect(throws: ParallaxAlignmentError.degenerateCorrelation) {
            try ParallaxReconstruction.reconstruct(inFloat(weak), options: options, continuing: flatReference)
        }
        options.flatCorrelation = .zeroShift
        let still = try ParallaxReconstruction.reconstruct(inFloat(weak), options: options, continuing: flatReference)
        #expect(zip(still.shifts, strong.shifts).allSatisfy { abs($0.row - $1.row) < 0.02 && abs($0.column - $1.column) < 0.02 })
        options.runningAverage = true
        let anchored = try ParallaxReconstruction.reconstruct(blank, options: options)
        #expect(anchored.shifts.allSatisfy { $0.row.isFinite && $0.column.isFinite } && anchored.shifts.contains { abs($0.row) > 0.5 })
    }

    /// A Float32 result can be made by hand, so its shifts can be anything: a roll by 2^63 - 1024 columns used to stop the program.
    @Test func aShiftPastEveryImage() throws {
        let rows = 3, columns = 1100, count = rows * columns
        let image = (0..<count).map { p -> Float in
            let along: Double = sin(Double(p % columns) * 0.05), across: Double = cos(Double(p / columns))
            return Float(1 + 0.3 * along + 0.2 * across)
        }
        let ones = [Float](repeating: 1, count: count)
        let prep = ParallaxStreamedPreprocessingResult(rows: rows, columns: columns, scanRows: rows, scanColumns: columns,
            detectorMask: [], detectorIndices: [[0, 0]], reciprocalVectors: [.init(row: 0, column: 1)], probeAnglesMrad: [],
            window: ones, stack: image, unshiftedStack: [], incoherentImage: [], initialError: 0)
        let far = ParallaxShift(row: 0, column: Double(sign: .plus, exponent: 63, significand: 1).nextDown)
        let previous = ParallaxStreamedReconstructionResult(rows: rows, columns: columns, alignedStack: image, stackMask: ones, shifts: [far],
                                                            image: image, mask: ones, errors: [0], binValues: [1])
        var options = ParallaxReconstructionOptions()
        options.alignmentBinValues = [1]
        #expect(try ParallaxReconstruction.reconstruct(prep, options: options, continuing: previous).image.allSatisfy(\.isFinite))
    }

    /// The fit moves a constant image with the others: four images planted one row apart per detector row, the fifth constant.
    @Test func aConstantImageMovesWithTheFit() throws {
        let rows = 9, columns = 11, offsets = [(0, 0), (-1, 0), (1, 0), (0, 1), (2, 0)]
        func value(_ r: Int, _ c: Int) -> Double {
            let y = Double((r + rows) % rows), x = Double(c)
            let wave: Double = 0.3 * sin(0.7 * y) * cos(1.1 * x), grain: Double = 0.1 * sin(y * y * 3 + x * x)
            return 1 + wave + grain
        }
        let stack = offsets.indices.map { i -> [Double] in
            (0..<rows * columns).map { p -> Double in i == 4 ? 1 : value(p / columns + offsets[i].0, p % columns) }
        }
        let vectors = offsets.map { (offset: (Int, Int)) -> ParallaxShift in ParallaxShift(row: Double(offset.0), column: Double(offset.1)) }
        let ones = [Double](repeating: 1, count: rows * columns)
        let prep = ParallaxPreprocessingResult(rows: rows, columns: columns, detectorIndices: offsets.map { [$0.0 + 2, $0.1 + 2] },
            reciprocalVectors: vectors, probeAngles: vectors, window: ones, stack: stack, unshiftedStack: stack, incoherentImage: stack[0], initialError: 0,
            scanRows: rows, scanColumns: columns, paddedWindow: ones)
        var options = ParallaxReconstructionOptions()
        options.alignmentBinValues = [1]; options.flatCorrelation = .zeroShift; options.centeredAlignmentBins = true
        let r = try ParallaxReconstruction.reconstruct(prep, options: options)
        print("constant image moved by \(r.shifts[4].row) \(r.shifts[4].column)")
        #expect(abs(r.shifts[4].row) > 0.1)
    }
}
