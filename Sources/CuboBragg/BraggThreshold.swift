//
//  BraggThreshold.swift
//  The lowest relative intensity of a disk that is not yet noise, measured from the scan itself (issue 142).
//
//  WHY. `minimumRelativeIntensity` is a share of the brightest disk, 0.005 in py4DSTEM. Where the faintest real disks and the
//  brightest noise lie on that scale depends on the exposure and on the brightest disk: on five published scans the rule below
//  gives 0.0011 to 0.012 (docs/bragg.md), so no fixed value serves them all.
//
//  THE RULE. A disk is usually there again at the next scan position, a noise maximum is not. A maximum of relative intensity a
//  is an unrepeated one at the threshold t when a >= t and neither the position before nor the one after has a maximum of at
//  least t / 2 within the match radius. The threshold is the lowest one at and above which at most one pattern in twenty holds an
//  unrepeated maximum. A partner may be half as bright because a disk near the threshold is above it in one pattern and below
//  it in the next. With b the brightest partner, a is unrepeated for 2b < t <= a, so the rule is evaluated exactly, without a
//  grid of trial thresholds.
//
//  WHERE IT COMES FROM. Neither py4DSTEM nor pyxem has it. Setting a threshold by the noise maxima it lets through is standard
//  (one false maximum per image in Rickgauer, Grigorieff & Denk 2017, doi:10.7554/eLife.25648, from a noise model). Here the
//  neighbours take the model's place, because a Poisson model at one height over the noise left 0.4, 2.5 and 13.6 noise
//  maxima a pattern on three of these scans. One pattern in twenty, half the threshold and the match radius are this kit's choices.
//
//  LIMITS. A noise maximum can have another one near its place in a neighbour by chance, and it does not count then: on
//  simulated scans up to twice as many patterns as asked for held one. What stands at the same place in every pattern (a hot
//  pixel, a seam between detector tiles) counts as repeated. Where the scan step is larger than the grains, real disks count as
//  unrepeated: the threshold comes out too high and weak disks are lost, or there is none (`Refusal.aboveRange`).
//

import CuboCore
import CuboVirtual
import Foundation

/// The disk threshold a scan's own noise asks for: the lowest `minimumRelativeIntensity` at and above which at most one pattern
/// in twenty holds a maximum that neither neighbouring scan position shows.
public struct BraggThreshold: Sendable, Equatable {
    public struct Settings: Sendable, Equatable {
        /// The share of patterns that may hold an unrepeated maximum, above 0 and below 1.
        public var unrepeatedShare = 0.05
        /// How many patterns are judged, spread over the scan (all of a smaller one). Each needs its two neighbours, and
        /// neighbours are shared, so about 7 patterns are read for 3 judged.
        public var patternCount = 600
        /// The thresholds considered. When even the lowest passes, it is the result; when the highest does not, there is none.
        public var range: ClosedRange<Double> = 0.0003...0.03

        public init() {}
    }

    /// Why a scan has no measured threshold.
    public enum Refusal: Error, Sendable, Hashable {
        /// No position has two neighbours in a scan line: fewer than three rows and fewer than three columns.
        case scanTooSmall
        /// Fewer patterns with a maximum than it takes for one of them to be within `Settings.unrepeatedShare`.
        case tooFewPatterns(Int)
        /// Too many patterns hold an unrepeated maximum even at the highest threshold considered. Either the scan step is larger
        /// than the grains, or the patterns are mostly noise.
        case aboveRange
    }

    /// What a threshold lets through in the judged patterns.
    public struct Point: Sendable, Hashable {
        public let threshold: Double
        /// The share of patterns with a maximum that neither neighbour shows.
        public let unrepeatedShare: Double
        /// Maxima at or above the threshold, per pattern (before `BraggDiskOptions.maximumPeaks`).
        public let disksPerPattern: Double
    }

    /// The measured threshold and what it lets through, or why there is none. It has three digits and is rounded up, so the
    /// number shown is the number used.
    public let outcome: Result<Point, Refusal>
    /// The same at the options' own `minimumRelativeIntensity`, to compare with; nil when no pattern could be judged.
    public let atGivenThreshold: Point?
    /// The same over `Settings.range`, 41 thresholds from low to high at equal ratios; empty when no pattern could be judged.
    public let curve: [Point]
    /// How many patterns were judged.
    public let patternCount: Int

    /// The measured `minimumRelativeIntensity`, nil when there is none.
    public var value: Double? { if case .success(let point) = outcome { point.threshold } else { nil } }

    /// Measures the threshold on patterns spread over `source`, detected with `options` (its `minimumRelativeIntensity`,
    /// `maximumPeaks` and `subpixel` aside). The same scan and options give the same result.
    ///
    /// - Parameters:
    ///   - probeRadius: the disk radius in pixels. Two maxima are the same disk within half of it, and at least within 1.5 pixels.
    ///   - isCancelled: polled between batches of patterns; when it returns true the call throws `CancellationError`.
    ///   - progress: called after each batch with the fraction done, in (0, 1].
    public static func measure(in source: some CubeSource, kernel: DetectorImage, options: BraggDiskOptions = BraggDiskOptions(),
                               probeRadius: Double? = nil, settings: Settings = Settings(),
                               isCancelled: @Sendable () -> Bool = { false },
                               progress: @Sendable (Double) -> Void = { _ in }) async throws -> BraggThreshold {
        try options.validate()
        try settings.validate()
        let shape = source.shape
        guard shape.detectorRows == kernel.detectorRows, shape.detectorColumns == kernel.detectorColumns else {
            throw CuboBraggError.shapeMismatch("the cube's detector is \(shape.detectorRows) × \(shape.detectorColumns), "
                + "the kernel \(kernel.detectorRows) × \(kernel.detectorColumns)")
        }
        let detector = try BraggDetector(kernel: kernel)
        var o = options
        o.minimumRelativeIntensity = settings.range.lowerBound / 2   // a partner may be half as bright
        o.maximumPeaks = .max
        let runs = runs(scanRows: shape.scanRows, scanColumns: shape.scanColumns, patternCount: settings.patternCount)
        let patternBytes = shape.detectorCount * MemoryLayout<Float>.stride
        let batch = max(1, ScanTiling.automaticTileBytes / (patternBytes * runLength))
        var judged: [Neighbourhood] = []
        for start in stride(from: 0, to: runs.count, by: batch) {
            try Task.checkCancellation()
            if isCancelled() { throw CancellationError() }
            let part = runs[start..<min(runs.count, start + batch)]
            var patterns: [DiffractionPattern] = []
            for run in part { for p in run { patterns.append(try await source.readPattern(row: p.row, column: p.column)) } }
            let found = try maxima(of: patterns, detector: detector, options: o)
            var first = 0
            for run in part {
                for k in stride(from: 1, to: run.count - 1, by: 2) {
                    guard let pattern = found[first + k] else { continue }
                    judged.append(Neighbourhood(pattern: pattern, neighbours: [found[first + k - 1] ?? [], found[first + k + 1] ?? []]))
                }
                first += run.count
            }
            progress(Double(start + part.count) / Double(runs.count))
        }
        return measure(judged, hadPositions: !runs.isEmpty, given: options.minimumRelativeIntensity,
                       matchRadius: matchRadius(probeRadius: probeRadius), settings: settings)
    }

    // MARK: The rule

    /// A judged pattern and its neighbours in the scan line: maxima with `intensity` relative to their own pattern's reference.
    struct Neighbourhood {
        var pattern: [BraggPeak]
        var neighbours: [[BraggPeak]]
    }

    static func matchRadius(probeRadius: Double?) -> Double {
        guard let probeRadius, probeRadius.isFinite else { return 1.5 }
        return max(1.5, probeRadius / 2)
    }

    /// The rule of the file header on patterns already detected down to half of `settings.range.lowerBound`.
    static func measure(_ judged: [Neighbourhood], hadPositions: Bool = true, given: Double, matchRadius: Double,
                        settings: Settings) -> BraggThreshold {
        let n = judged.count
        func nothing(_ why: Refusal) -> BraggThreshold {
            BraggThreshold(outcome: .failure(why), atGivenThreshold: nil, curve: [], patternCount: n)
        }
        guard hadPositions else { return nothing(.scanTooSmall) }
        let allowed = Int(settings.unrepeatedShare * Double(n) + 1e-9)
        guard allowed >= 1 else { return nothing(.tooFewPatterns(n)) }

        let spans = judged.map { unrepeatedSpans($0, matchRadius: matchRadius) }
        func point(_ t: Double) -> Point {
            let unrepeated = spans.count { $0.contains { $0.above < t && t <= $0.upTo } }
            let disks = judged.reduce(0) { sum, one in sum + one.pattern.count { $0.intensity >= t } }
            return Point(threshold: t, unrepeatedShare: Double(unrepeated) / Double(n), disksPerPattern: Double(disks) / Double(n))
        }

        // From the brightest threshold down: a pattern counts from `upTo` on and no longer at `above`.
        var changes: [(at: Double, by: Int)] = []
        for span in spans.joined() { changes += [(span.upTo, 1), (span.above, -1)] }
        changes.sort { $0.at > $1.at }
        var count = 0, k = 0
        var threshold = settings.range.lowerBound
        while k < changes.count {
            let at = changes[k].at
            while k < changes.count, changes[k].at == at { count += changes[k].by; k += 1 }
            if count > allowed { threshold = max(threshold, justAbove(at)); break }
        }

        let low = settings.range.lowerBound, high = settings.range.upperBound, steps = 40
        let curve = (0...steps).map { (i: Int) -> Point in point(low * pow(high / low, Double(i) / Double(steps))) }
        return BraggThreshold(outcome: threshold <= high ? .success(point(threshold)) : .failure(.aboveRange),
                              atGivenThreshold: point(given), curve: curve, patternCount: n)
    }

    /// The thresholds at which a pattern holds an unrepeated maximum: above `above`, up to and with `upTo`, brightest first and
    /// apart from each other.
    static func unrepeatedSpans(_ one: Neighbourhood, matchRadius: Double) -> [(above: Double, upTo: Double)] {
        let neighbours = one.neighbours.map { $0.sorted { $0.row < $1.row } }
        var spans: [(above: Double, upTo: Double)] = []
        for peak in one.pattern {
            var partner = 0.0
            for peaks in neighbours {
                // The first that is not too far up; from there to the last that is not too far down.
                var low = 0, high = peaks.count
                while low < high {
                    let middle = (low + high) / 2
                    if peaks[middle].row < peak.row - matchRadius { low = middle + 1 } else { high = middle }
                }
                while low < peaks.count, peaks[low].row <= peak.row + matchRadius {
                    if hypot(peaks[low].row - peak.row, peaks[low].column - peak.column) < matchRadius {
                        partner = max(partner, peaks[low].intensity)
                    }
                    low += 1
                }
            }
            if 2 * partner < peak.intensity { spans.append((2 * partner, peak.intensity)) }
        }
        spans.sort { $0.upTo > $1.upTo }
        var joined: [(above: Double, upTo: Double)] = []
        for span in spans {
            if let last = joined.last, span.upTo >= last.above {
                joined[joined.count - 1].above = min(last.above, span.above)
            } else {
                joined.append(span)
            }
        }
        return joined
    }

    /// The next number of three digits above `value`.
    static func justAbove(_ value: Double) -> Double {
        guard value > 0 else { return 0 }
        let digits = 2 - Int(log10(value).rounded(.down))
        let scale = pow(10, Double(digits))
        var steps = (value * scale).rounded(.down) + 1
        if steps / scale <= value { steps += 1 }   // 0.0012 · 100 000 is 119.99…
        return steps / scale
    }

    // MARK: Positions and detection

    /// Patterns in one run of neighbours: every second one inside it is judged, so three in seven.
    static let runLength = 7

    /// Runs of neighbouring positions, spread over the scan and the same on every call. They lie along the scan rows, in a scan
    /// of fewer than three columns down the columns. Empty when no position has two neighbours.
    static func runs(scanRows: Int, scanColumns: Int, patternCount: Int) -> [[(row: Int, column: Int)]] {
        let alongRows = scanColumns >= 3
        let lines = alongRows ? scanRows : scanColumns, length = alongRows ? scanColumns : scanRows
        guard length >= 3 else { return [] }
        let size = min(runLength, length), perLine = length / size, total = lines * perLine
        let judgedPerRun = (size - 1) / 2
        let wanted = min(total, (patternCount + judgedPerRun - 1) / judgedPerRun)
        // Steps of about 0.618 of all runs, a number without a common factor with them: no run twice, no pattern of the scan met
        // in step.
        var step = max(1, Int(Double(total) * 0.618))
        while greatestCommonDivisor(step, total) != 1 { step += 1 }
        return (0..<wanted).map { k in
            let index = k * step % total, line = index / perLine, start = index % perLine * size
            return (start..<(start + size)).map { alongRows ? (line, $0) : ($0, line) }
        }
    }

    private static func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int { b == 0 ? a : greatestCommonDivisor(b, a % b) }

    /// The maxima of each pattern as the relative cut sees them (`intensity` over the reference, at the pixel of the maximum),
    /// at their parabolic positions. Nil for a pattern without a reference maximum.
    private static func maxima(of patterns: [DiffractionPattern], detector: BraggDetector,
                               options: BraggDiskOptions) throws -> [[BraggPeak]?] {
        var found = [[BraggPeak]?](repeating: nil, count: patterns.count)
        var failures = [(any Error)?](repeating: nil, count: patterns.count)
        found.withUnsafeMutableBufferPointer { found in
            failures.withUnsafeMutableBufferPointer { failures in
                guard let out = found.baseAddress, let fail = failures.baseAddress else { return }
                let o = SharedBuffer(base: out), f = SharedBuffer(base: fail)
                DispatchQueue.concurrentPerform(iterations: patterns.count) { k in
                    do { o.base[k] = try maxima(of: patterns[k], detector: detector, options: options) } catch { f.base[k] = error }
                }
            }
        }
        if let error = failures.lazy.compactMap({ $0 }).first { throw error }
        return found
    }

    private static func maxima(of pattern: DiffractionPattern, detector: BraggDetector, options: BraggDiskOptions) throws -> [BraggPeak]? {
        let rows = pattern.detectorRows, columns = pattern.detectorColumns
        let image = try DetectorImage(detectorRows: rows, detectorColumns: columns, values: pattern.values.map { Double($0) }, path: .cpu)
        let correlation = try detector.correlate(image, options: options).real
        var pixel = options, parabolic = options
        pixel.subpixel = .pixel
        parabolic.subpixel = .parabolic
        let (peaks, funnel) = try BraggMaxima.findWithFunnel(in: correlation, rows: rows, columns: columns, options: pixel)
        guard let reference = funnel.relativeReferenceIntensity, reference > 0 else { return nil }
        // The refinement follows the selection and keeps its order.
        let places = try BraggMaxima.find(in: correlation, rows: rows, columns: columns, options: parabolic)
        return zip(peaks, places).map { BraggPeak(row: $1.row, column: $1.column, intensity: $0.intensity / reference) }
    }
}

extension BraggThreshold.Settings {
    /// Throws `CuboBraggError.invalidOption` for a share outside (0, 1), no patterns, or a range that does not start above 0.
    func validate() throws {
        guard unrepeatedShare > 0, unrepeatedShare < 1 else {
            throw CuboBraggError.invalidOption("unrepeatedShare must be above 0 and below 1 (\(unrepeatedShare))")
        }
        guard patternCount > 0 else { throw CuboBraggError.invalidOption("patternCount must be above 0 (\(patternCount))") }
        guard range.lowerBound > 0, range.upperBound.isFinite else {
            throw CuboBraggError.invalidOption("the range of thresholds must start above 0 and end (\(range))")
        }
    }
}
