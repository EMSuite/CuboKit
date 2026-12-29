import CuboCore
@testable import CuboParallax
import Foundation
import Testing

/// The upsampled image, the position correction and the depth sections on every core (CuboKit#94) have the bits of the plain loops they
/// replace, whatever the number of workers.
@Suite struct SubpixelCoresTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let name: String, rows: Int, columns: Int, factor: Double, order: Int?, shift: Double, offset: Double
        var testDescription: String { name }
    }
    static let workers = [1, 2, 3, 7, 64]
    static let cases = [
        Case(name: "bilinear", rows: 12, columns: 9, factor: 2, order: nil, shift: 1.7, offset: 0),
        Case(name: "bilinear with offsets", rows: 12, columns: 9, factor: 1.6, order: nil, shift: 1.7, offset: 0.8),
        Case(name: "shifts past the edges", rows: 11, columns: 8, factor: 2, order: nil, shift: 40, offset: 0),
        Case(name: "offsets longer than the image", rows: 7, columns: 10, factor: 2, order: nil, shift: 1, offset: 9),
        Case(name: "Lanczos 3 with offsets", rows: 12, columns: 9, factor: 2, order: 3, shift: 1.7, offset: 0.8),
        Case(name: "Lanczos wider than the image", rows: 5, columns: 4, factor: 1, order: 4, shift: 1.7, offset: 0.3),
        Case(name: "one row for each core", rows: 3, columns: 9, factor: 1, order: nil, shift: 1.7, offset: 0.8),
    ]

    static func bits(_ values: [Double]) -> [UInt64] { values.map(\.bitPattern) }
    static func images(_ count: Int, _ rows: Int, _ columns: Int) -> [[Double]] {
        (0..<count).map { (b: Int) -> [Double] in
            (0..<rows * columns).map { (k: Int) -> Double in 1 + 0.3 * sin(Double(k * 7 + b * 13)) + 0.1 * cos(Double(k / columns) + Double(b)) }
        }
    }
    static func shifts(_ count: Int, _ size: Double) -> [ParallaxShift] {
        (0..<count).map { (b: Int) -> ParallaxShift in ParallaxShift(row: size * sin(Double(b + 1)), column: size * cos(Double(3 * b))) }
    }
    static func offsets(_ n: Int, _ size: Double) -> ParallaxProbeOffsets {
        ParallaxProbeOffsets(rows: (0..<n).map { (k: Int) -> Double in size * sin(Double(5 * k)) }, columns: (0..<n).map { (k: Int) -> Double in size * cos(Double(3 * k)) })
    }

    // MARK: - the plain loops

    static func wrap(_ v: Int, _ n: Int) -> Int { ((v % n) + n) % n }

    static func plainBlur(_ source: [Double], _ rows: Int, _ columns: Int, _ sigma: Double) -> [Double] {
        let radius = Int(4 * sigma + 0.5)
        guard radius > 0 else { return source }
        var taps = (-radius...radius).map { (o: Int) -> Double in exp(-Double(o * o) / (2 * sigma * sigma)) }
        let sum = taps.reduce(0, +)
        taps = taps.map { $0 / sum }
        func reflect(_ v: Int, _ n: Int) -> Int {
            guard n > 1 else { return 0 }
            var i = v
            while i < 0 || i >= n { i = i < 0 ? -i - 1 : 2 * n - i - 1 }
            return i
        }
        var along = source, out = source
        for r in 0..<rows { for c in 0..<columns {
            var s = 0.0
            for o in -radius...radius { s += source[r * columns + reflect(c + o, columns)] * taps[o + radius] }
            along[r * columns + c] = s
        } }
        for r in 0..<rows { for c in 0..<columns {
            var s = 0.0
            for o in -radius...radius { s += along[reflect(r + o, rows) * columns + c] * taps[o + radius] }
            out[r * columns + c] = s
        } }
        return out
    }

    static func plainImage(_ k: Case, _ images: [[Double]], _ shifts: [ParallaxShift], _ offsets: ParallaxProbeOffsets?, sigma: Double) -> [Double] {
        let outRows = Int((Double(k.rows) * k.factor).rounded(.toNearestOrEven)), outColumns = Int((Double(k.columns) * k.factor).rounded(.toNearestOrEven))
        func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(.pi * x) / (.pi * x) }
        var count = [Double](repeating: 0, count: outRows * outColumns), sum = count
        for (b, image) in images.enumerated() { for r in 0..<k.rows { for c in 0..<k.columns {
            let o = r * k.columns + c
            let xr = (Double(r) + (offsets?.rows[o] ?? 0) + shifts[b].row) * k.factor
            let xc = (Double(c) + (offsets?.columns[o] ?? 0) + shifts[b].column) * k.factor
            let fr = Int(floor(xr)), fc = Int(floor(xc)), dr = xr - Double(fr), dc = xc - Double(fc)
            func add(_ i: Int, _ j: Int, _ w: Double) {
                let t = wrap(fr + i, outRows) * outColumns + wrap(fc + j, outColumns)
                count[t] += w; sum[t] += w * image[o]
            }
            if let order = k.order {
                for i in (1 - order)...order { for j in (1 - order)...order {
                    let row: Double = sinc(Double(i) - dr) * sinc((Double(i) - dr) / Double(order))
                    let column: Double = sinc(Double(j) - dc) * sinc((Double(i) - dc) / Double(order))
                    add(i, j, row * column)
                } }
            } else {
                add(0, 0, (1 - dr) * (1 - dc)); add(1, 0, dr * (1 - dc)); add(0, 1, (1 - dr) * dc); add(1, 1, dr * dc)
            }
        } } }
        count = plainBlur(count, outRows, outColumns, sigma * k.factor); sum = plainBlur(sum, outRows, outColumns, sigma * k.factor)
        return zip(sum, count).map { $1 > 1e-3 ? $0 / $1 : 1 }
    }

    // MARK: - the tests

    @Test(arguments: cases) func theUpsampledImage(_ k: Case) throws {
        let images = Self.images(5, k.rows, k.columns), shifts = Self.shifts(5, k.shift)
        let offsets = k.offset == 0 ? nil : Self.offsets(k.rows * k.columns, k.offset)
        for sigma in [0, 0.125, 0.9] {
            let plain = Self.bits(Self.plainImage(k, images, shifts, offsets, sigma: sigma))
            for workers in Self.workers {
                let image = try ParallaxCores.$fixed.withValue(workers) {
                    try ParallaxSubpixel.kernelDensity(images: images, rows: k.rows, columns: k.columns, shifts: shifts, factor: k.factor,
                                                       sigmaPixels: sigma, lanczosOrder: k.order, probeOffsets: offsets).image
                }
                #expect(Self.bits(image) == plain, "\(workers) workers, sigma \(sigma)")
            }
        }
    }

    @Test func theScores() throws {
        let rows = 9, columns = 7, n = rows * columns, images = Self.images(6, rows, columns), shifts = Self.shifts(6, 3)
        let offsets = Self.offsets(n, 1.3), window = (0..<n).map { (k: Int) -> Double in Double(k % 5) / 4 }
        let image = Self.images(1, 18, 14)[0], factor = 2.0
        func plain<T: BinaryFloatingPoint>(_ type: T.Type) -> [T] {
            (0..<n).map { (o: Int) -> T in
                var sum: T = 0
                for b in 0..<6 {
                    let xr = (T(o / columns) + T(offsets.rows[o]) + T(shifts[b].row)) * T(factor), xc = (T(o % columns) + T(offsets.columns[o]) + T(shifts[b].column)) * T(factor)
                    let fr = Int(xr.rounded(.down)), fc = Int(xc.rounded(.down)), a: T = xr - T(fr), q: T = xc - T(fc)
                    func at(_ i: Int, _ j: Int) -> T { T(image[Self.wrap(fr + i, 18) * 14 + Self.wrap(fc + j, 14)]) }
                    var v: T = at(0, 0) * (1 - a) * (1 - q)
                    v += at(1, 0) * a * (1 - q)
                    v += at(0, 1) * (1 - a) * q
                    v += at(1, 1) * a * q
                    sum += abs(v - T(images[b][o]))
                }
                return sum / 6 * T(window[o])
            }
        }
        func made<T: BinaryFloatingPoint & Sendable>(_ type: T.Type, _ workers: Int) throws -> [T] {
            try ParallaxCores.$fixed.withValue(workers) {
                try ParallaxSubpixel.scores(image.map { T($0) }, imageRows: 18, imageColumns: 14, factor: T(factor), images: images.map { $0.map { T($0) } },
                                            rows: rows, columns: columns, shifts: shifts.map { (T($0.row), T($0.column)) }, dr: offsets.rows.map { T($0) },
                                            dc: offsets.columns.map { T($0) }, window: window.map { T($0) })
            }
        }
        for workers in Self.workers {
            #expect(try made(Double.self, workers).map(\.bitPattern) == plain(Double.self).map(\.bitPattern), "Double, \(workers) workers")
            #expect(try made(Float.self, workers).map(\.bitPattern) == plain(Float.self).map(\.bitPattern), "Float, \(workers) workers")
        }
    }

    @Test(arguments: [ParallaxPositionCorrectionVariant.py4DSTEM, .application]) func thePositionCorrection(_ variant: ParallaxPositionCorrectionVariant) throws {
        let rows = 11, columns = 8, n = rows * columns
        var options = ParallaxPositionCorrectionOptions(iterations: 3)
        options.variant = variant
        func run(_ workers: Int) throws -> [UInt64] {
            try ParallaxCores.$fixed.withValue(workers) {
                let result = try ParallaxSubpixel.correctPositions(images: Self.images(5, rows, columns), rows: rows, columns: columns, shifts: Self.shifts(5, 1.7),
                    window: [Double](repeating: 1, count: n), scanSampling: .init(row: 1, column: 1), factor: 2, options: options)
                #expect(result.offsets.rows.contains { $0 != 0 })
                return Self.bits(result.offsets.rows + result.offsets.columns + result.scores + result.image.image)
            }
        }
        let one = try run(1)
        for workers in Self.workers.dropFirst() { #expect(try run(workers) == one, "\(workers) workers") }
    }

    /// The depth sections of the plain loop: one image after the other, each transform on its own.
    static func plainSection(_ stack: [[Double]], _ rows: Int, _ columns: Int, _ angles: [ParallaxShift], defocus: Double, limit: Double, depth: Double) -> [Double] {
        let fft = FFT2D(rows: rows, columns: columns)
        var mean = [Double](repeating: 0, count: rows * columns)
        for (image, angle) in zip(stack, angles) {
            var re = image, im = [Double](repeating: 0, count: rows * columns)
            fft.transform(&re, &im, inverse: false)
            let sr: Double = -angle.row * depth / 1.2, sc: Double = -angle.column * depth / 1.1
            for r in 0..<rows { for c in 0..<columns {
                let i = r * columns + c, fr = parallaxFrequency(r, rows), fc = parallaxFrequency(c, columns)
                let kr: Double = fr / 1.2, kc: Double = fc / 1.1
                let q2: Double = kr * kr + kc * kc
                let s: Double = sin(Double.pi * 0.025 * defocus * q2)
                let sign: Double = i == 0 || s == 0 ? 0 : s > 0 ? 1 : -1
                let m: Double = sign * (1 / (1 + pow(q2, 1) / pow(limit, 2)))
                let phase: Double = -2 * Double.pi * (fr * sr + fc * sc)
                let cs: Double = cos(phase) * m, sn: Double = sin(phase) * m
                let a = re[i], b = im[i]
                re[i] = a * cs - b * sn
                im[i] = a * sn + b * cs
            } }
            fft.transform(&re, &im, inverse: true)
            for i in mean.indices { mean[i] += re[i] }
        }
        return mean.map { $0 / Double(stack.count) }
    }

    /// 9 x 8 takes the transform without scratch, 16 x 24 the one with it.
    @Test(arguments: [(9, 8), (16, 24)]) func theDepthSections(_ rows: Int, _ columns: Int) throws {
        let stack = Self.images(7, rows, columns), angles = Self.shifts(7, 0.02), depths: [Double] = [-50, 0, 120]
        func run(_ workers: Int) throws -> [UInt64] {
            try ParallaxCores.$fixed.withValue(workers) {
                Self.bits(try ParallaxDepthSectioning.section(stack: stack, rows: rows, columns: columns, probeAngles: angles, sampling: .init(row: 1.2, column: 1.1),
                    wavelength: 0.025, ctf: .defocusOnly(c1Angstrom: 80), depthsAngstrom: depths, informationLimit: 0.4).flatMap { $0 })
            }
        }
        let plain = Self.bits(depths.flatMap { Self.plainSection(stack, rows, columns, angles, defocus: 80, limit: 0.4, depth: $0) })
        for workers in Self.workers { #expect(try run(workers) == plain, "\(workers) workers") }
    }

    /// No batch takes more than its limit unless it is a single image, and none is smaller than it must be.
    @Test(arguments: Array(1...64)) func theBatchesKeepToTheirMemory(_ cores: Int) {
        ParallaxCores.$fixed.withValue(cores) {
            for (kept, working) in [(8, 40), (8, 8), (0, 32), (16, 0)] {
                for side in [64, 256, 512, 1024, 1500, 2048, 4096, 8192] {
                    let limit = 256 << 20, k = kept * side * side, w = working * side * side
                    func bytes(_ images: Int) -> Int { images * k + min(images, cores) * w }
                    let size = ParallaxCores.batchSize(kept: k, working: w)
                    #expect(size >= 1, "a batch of none would never end")
                    #expect(size == 1 || bytes(size) <= limit, "\(side), \(kept) and \(working)")
                    #expect(size == 2 * cores || bytes(size + 1) > limit, "\(side), \(kept) and \(working)")
                }
            }
            #expect(ParallaxCores.batchSize(kept: 0, working: 0) == 2 * cores)
        }
    }

    /// Doubles a pixel that a depth plane holds: 16 x 24 is a size vDSP's DFT takes, 9 x 8 is not.
    @Test func theBytesOfADepthPlane() {
        let with = ParallaxDepthSectioner.bytes(FFT2D(rows: 16, columns: 24)), without = ParallaxDepthSectioner.bytes(FFT2D(rows: 9, columns: 8))
        #expect(with == (3072, 3072, 12288))
        #expect(without == (576, 576, 0))
    }

    @Test func badOffsetsAreRefused() {
        let images = Self.images(2, 4, 3), shifts = Self.shifts(2, 1)
        for bad in [Double.nan, .infinity, -.infinity, 1e13, -1e13] {
            for place in [0, 7, 11] {
                var wrong = [Double](repeating: 0, count: 12)
                wrong[place] = bad
                let right = [Double](repeating: 0, count: 12)
                for offsets in [ParallaxProbeOffsets(rows: wrong, columns: right), .init(rows: right, columns: wrong)] {
                    #expect(throws: ParallaxError.invalidInput) {
                        try ParallaxSubpixel.kernelDensity(images: images, rows: 4, columns: 3, shifts: shifts, factor: 1.5, probeOffsets: offsets)
                    }
                }
            }
        }
    }

    /// The question comes before each batch: a yes after the first one ends the pass within it.
    @Test func cancelStopsTheDepthSections() throws {
        let stack = Self.images(12, 6, 5)
        func asked(until limit: Int) -> Int {
            var questions = 0
            ParallaxCores.$fixed.withValue(2) {
                #expect(throws: CancellationError.self) {
                    try ParallaxDepthSectioning.section(stack: stack, rows: 6, columns: 5, probeAngles: Self.shifts(12, 0.02), sampling: .init(row: 1, column: 1),
                        wavelength: 0.025, ctf: .defocusOnly(c1Angstrom: 80), depthsAngstrom: [0, 10], isCancelled: { questions += 1; return questions >= limit })
                }
            }
            return questions
        }
        // 12 images, 4 a batch: 3 questions for the transforms, then 1 and 3 for each plane
        for limit in 1...11 { #expect(asked(until: limit) == limit) }
    }
}
