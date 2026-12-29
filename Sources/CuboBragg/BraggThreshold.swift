//
//  BraggThreshold.swift
//  The lowest relative intensity of a disk that is not yet noise, measured from the scan itself (issue 142).
//
//  WHY. `minimumRelativeIntensity` is a share of the brightest disk, 0.005 in py4DSTEM. Where the faintest real disks and the
//  brightest noise lie on that scale depends on the exposure and on the brightest disk: on five published scans the rule below
//  gives 0.0012 to 0.012 (docs/bragg.md), so no fixed value serves them all.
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
//  The absolute cut works the same way: a partner may have half of `minimumAbsoluteIntensity`.
//
//  LIMITS. A noise maximum can have another one near its place in a neighbour by chance, and it does not count then. The
//  share grows as the match radius nears the peak spacing: on simulated scans with 5 px spacing 5 to 8 % of the patterns held one
//  at radii up to 3 px, 11 to 19 % at 4.5 px. What stands at the same place in every pattern (a hot pixel, a seam between
//  detector tiles) counts as repeated. Where the scan step is larger than the grains, real disks count as unrepeated: the
//  threshold comes out too high and weak disks are lost, or there is none (`Refusal.aboveRange`).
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
        /// How many patterns are judged, on an even grid over the scan (up to one grid row more). In a smaller scan every
        /// position with two neighbours is. The neighbours are read too, so up to three patterns for one judged.
        public var patternCount = 600
        /// The thresholds considered. When all of them pass, the lowest is the result; when the highest does not, there is none.
        public var range: ClosedRange<Double> = 0.0003...0.03

        public init() {}
    }

    /// Why a scan has no measured threshold.
    public enum Refusal: Error, Sendable, Hashable, LocalizedError {
        /// No position has two neighbours in a scan line: fewer than three rows and fewer than three columns.
        case scanTooSmall
        /// Fewer judged patterns than it takes for one of them to be within `Settings.unrepeatedShare`. A pattern is judged when
        /// it and both its neighbours have maxima, among them the reference of the relative cut.
        case tooFewPatterns(Int)
        /// Too many patterns hold an unrepeated maximum at the highest threshold considered. Either the scan step is larger than
        /// the grains, or the patterns are mostly noise.
        case aboveRange

        public var errorDescription: String? {
            switch self {
            case .scanTooSmall: "Bragg disk threshold: no scan position has a neighbour on both sides"
            case .tooFewPatterns(let n): "Bragg disk threshold: only \(n) patterns could be compared with both neighbours"
            case .aboveRange:
                "Bragg disk threshold: even at the highest threshold tried, too many patterns hold a disk that neither neighbour shows"
            }
        }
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
    /// `maximumPeaks` and `subpixel` aside). The same scan and options give the same result. Runs off the caller's actor. Throws
    /// what `BraggDisks.detectAll` throws for the options, the shapes and a pattern that fails.
    ///
    /// - Parameters:
    ///   - probeRadius: the disk radius in pixels, above 0. Two maxima are the same disk within half of it, and at least within
    ///     1.5 pixels; nil takes 1.5.
    ///   - isCancelled: polled between batches of patterns; when it returns true the call throws `CancellationError`.
    ///   - progress: called after each batch with the fraction done, in (0, 1], 1 after the last.
    public static func measure(in source: some CubeSource, kernel: DetectorImage, options: BraggDiskOptions = BraggDiskOptions(),
                               probeRadius: Double? = nil, settings: Settings = Settings(),
                               isCancelled: @Sendable () -> Bool = { false },
                               progress: @Sendable (Double) -> Void = { _ in }) async throws -> BraggThreshold {
        try await withInterruption(nil) {
            try await measured(source, kernel, options, probeRadius, settings, batchBytes: ScanTiling.automaticTileBytes,
                               isCancelled, progress)
        }
    }

    /// `measure`, reading about `batchBytes` of patterns at a time.
    static func measured(_ source: some CubeSource, _ kernel: DetectorImage, _ options: BraggDiskOptions, _ probeRadius: Double?,
                         _ settings: Settings, batchBytes: Int, _ isCancelled: @Sendable () -> Bool = { false },
                         _ progress: @Sendable (Double) -> Void = { _ in }) async throws -> BraggThreshold {
        try options.validate()
        try settings.validate()
        if let probeRadius, !(probeRadius > 0 && probeRadius.isFinite) {
            throw CuboBraggError.invalidOption("probeRadius must be finite and above 0 (\(probeRadius))")
        }
        let shape = source.shape
        guard shape.detectorRows == kernel.detectorRows, shape.detectorColumns == kernel.detectorColumns else {
            throw CuboBraggError.shapeMismatch("the cube's detector is \(shape.detectorRows) × \(shape.detectorColumns), "
                + "the kernel \(kernel.detectorRows) × \(kernel.detectorColumns)")
        }
        let detector = try BraggDetector(kernel: kernel)
        let given = options.minimumRelativeIntensity
        // Down to half of the lowest threshold asked about, for the partners; never 0, which would switch the reference off.
        let lowest = max(min(settings.range.lowerBound, given) / 2, .leastNormalMagnitude)
        let places = positions(scanRows: shape.scanRows, scanColumns: shape.scanColumns, patternCount: settings.patternCount)
        let patternBytes = shape.detectorCount * MemoryLayout<Float>.stride
        let batch = max(1, batchBytes / (3 * patternBytes))
        var judged: [Neighbourhood] = []
        var known: [Int: Maxima?] = [:]   // by scan-order index; what the last batch and this one share is not read twice
        for start in stride(from: 0, to: places.count, by: batch) {
            try Task.checkCancellation()
            if isCancelled() { throw CancellationError() }
            let part = places[start..<min(places.count, start + batch)]
            let needed = Set(part.flatMap { [$0.before, $0.at, $0.after] })
            known = known.filter { needed.contains($0.key) }
            let new = needed.filter { !known.keys.contains($0) }.sorted()
            var patterns: [DiffractionPattern] = []
            for index in new {
                patterns.append(try await source.readPattern(row: index / shape.scanColumns, column: index % shape.scanColumns))
            }
            for (index, found) in zip(new, try maxima(of: patterns, detector: detector, options: options, lowest: lowest)) {
                known.updateValue(found, forKey: index)
            }
            for place in part {
                guard let own = known[place.at] ?? nil, let before = known[place.before] ?? nil,
                      let after = known[place.after] ?? nil, !own.maxima.isEmpty else { continue }
                judged.append(Neighbourhood(pattern: own.maxima, neighbours: [before.partners, after.partners]))
            }
            progress(Double(start + part.count) / Double(places.count))
        }
        return measure(judged, hadPositions: !places.isEmpty, given: given, matchRadius: matchRadius(probeRadius: probeRadius),
                       settings: settings)
    }

    // MARK: The rule

    /// A judged pattern and its neighbours in the scan line: maxima with `intensity` relative to their own pattern's reference.
    struct Neighbourhood {
        var pattern: [BraggPeak]
        var neighbours: [[BraggPeak]]
    }

    static func matchRadius(probeRadius: Double?) -> Double {
        max(1.5, (probeRadius ?? 0) / 2)
    }

    /// The rule of the file header on patterns already detected down to half of `settings.range.lowerBound`.
    static func measure(_ judged: [Neighbourhood], hadPositions: Bool = true, given: Double, matchRadius: Double,
                        settings: Settings) -> BraggThreshold {
        let n = judged.count
        func nothing(_ why: Refusal) -> BraggThreshold {
            BraggThreshold(outcome: .failure(why), atGivenThreshold: nil, curve: [], patternCount: n)
        }
        guard hadPositions else { return nothing(.scanTooSmall) }
        guard n > 0 else { return nothing(.tooFewPatterns(0)) }

        let spans = judged.map { unrepeatedSpans($0, matchRadius: matchRadius) }
        func point(_ t: Double) -> Point {
            let unrepeated = spans.count { $0.contains { $0.above < t && t <= $0.upTo } }
            let disks = judged.reduce(0) { sum, one in sum + one.pattern.count { $0.intensity >= t } }
            return Point(threshold: t, unrepeatedShare: Double(unrepeated) / Double(n), disksPerPattern: Double(disks) / Double(n))
        }

        let low = settings.range.lowerBound, high = settings.range.upperBound, steps = 40
        let curve = (0...steps).map { (i: Int) -> Point in point(low * pow(high / low, Double(i) / Double(steps))) }
        func result(_ outcome: Result<Point, Refusal>) -> BraggThreshold {
            BraggThreshold(outcome: outcome, atGivenThreshold: point(given), curve: curve, patternCount: n)
        }
        let allowed = Int(settings.unrepeatedShare * Double(n) + 1e-9)
        guard allowed >= 1 else { return result(.failure(.tooFewPatterns(n))) }

        // From the highest threshold down: a pattern counts from `upTo` on and no longer at `above`.
        var changes: [(at: Double, by: Int)] = []
        for span in spans.joined() where span.above < high { changes += [(min(span.upTo, high), 1), (span.above, -1)] }
        changes.sort { $0.at > $1.at }
        var count = 0, k = 0
        var threshold: Double? = low
        while k < changes.count, changes[k].at >= low {
            let at = changes[k].at
            while k < changes.count, changes[k].at == at { count += changes[k].by; k += 1 }
            if count > allowed { threshold = at < high ? min(justAbove(at), high) : nil; break }
        }
        guard let threshold else { return result(.failure(.aboveRange)) }
        return result(.success(point(threshold)))
    }

    /// The thresholds at which a pattern holds an unrepeated maximum: above `above`, up to and with `upTo`, brightest first and
    /// apart from each other.
    static func unrepeatedSpans(_ one: Neighbourhood, matchRadius: Double) -> [(above: Double, upTo: Double)] {
        let neighbours = one.neighbours.map { $0.sorted { $0.row < $1.row } }
        var spans: [(above: Double, upTo: Double)] = []
        for peak in one.pattern {
            var partner = -Double.infinity   // none: unrepeated at every threshold, 0 included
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

    /// The positions to judge, as scan-order indices with those of their neighbours: an even grid over all positions that have
    /// two, in scan order (down the columns in a scan of fewer than three columns). Empty when no position has two.
    static func positions(scanRows: Int, scanColumns: Int, patternCount: Int) -> [(before: Int, at: Int, after: Int)] {
        let alongRows = scanColumns >= 3
        let lines = alongRows ? scanRows : scanColumns
        let places = (alongRows ? scanColumns : scanRows) - 2   // of a line, those with two neighbours
        guard lines > 0, places > 0 else { return [] }
        let wanted = min(patternCount, lines * places)
        // As many lines and places as make the grid about square on the scan.
        let share: Double = Double(wanted) * Double(lines) / Double(places)
        let placeCount = min(places, dividedUp(wanted, by: min(lines, max(1, Int(share.squareRoot().rounded(.up))))))
        let lineCount = min(lines, dividedUp(wanted, by: placeCount))
        let step = alongRows ? 1 : scanColumns
        return (0..<lineCount).flatMap { (i: Int) -> [(before: Int, at: Int, after: Int)] in
            let line = (2 * i + 1) * lines / (2 * lineCount)
            return (0..<placeCount).map { (j: Int) -> (before: Int, at: Int, after: Int) in
                let place = 1 + (2 * j + 1) * places / (2 * placeCount)
                let at = alongRows ? line * scanColumns + place : place * scanColumns + line
                return (at - step, at, at + step)
            }
        }
    }

    private static func dividedUp(_ a: Int, by b: Int) -> Int { a / b + (a % b == 0 ? 0 : 1) }

    /// One pattern's maxima at their parabolic positions, `intensity` over the reference of the relative cut.
    struct Maxima {
        /// Above the options' absolute cut.
        var maxima: [BraggPeak]
        /// Above half of it: what a neighbour is compared with.
        var partners: [BraggPeak]
    }

    /// Down to the relative intensity `lowest`. Nil for a pattern without a reference maximum.
    private static func maxima(of patterns: [DiffractionPattern], detector: BraggDetector, options: BraggDiskOptions,
                               lowest: Double) throws -> [Maxima?] {
        var found = [Maxima?](repeating: nil, count: patterns.count)
        var failures = [(any Error)?](repeating: nil, count: patterns.count)
        found.withUnsafeMutableBufferPointer { found in
            failures.withUnsafeMutableBufferPointer { failures in
                guard let out = found.baseAddress, let fail = failures.baseAddress else { return }
                let o = SharedBuffer(base: out), f = SharedBuffer(base: fail)
                DispatchQueue.concurrentPerform(iterations: patterns.count) { k in
                    do {
                        o.base[k] = try maxima(of: patterns[k], detector: detector, options: options, lowest: lowest)
                    } catch { f.base[k] = error }
                }
            }
        }
        if let error = failures.lazy.compactMap({ $0 }).first { throw error }
        return found
    }

    private static func maxima(of pattern: DiffractionPattern, detector: BraggDetector, options: BraggDiskOptions,
                               lowest: Double) throws -> Maxima? {
        let rows = pattern.detectorRows, columns = pattern.detectorColumns
        let image = try DetectorImage(detectorRows: rows, detectorColumns: columns, values: pattern.values.map { Double($0) }, path: .cpu)
        let correlation = try detector.correlate(image, options: options).real
        func relative(absolute: Double) throws -> [BraggPeak]? {
            var pixel = options
            pixel.minimumAbsoluteIntensity = absolute
            pixel.minimumRelativeIntensity = lowest
            pixel.maximumPeaks = .max
            var parabolic = pixel
            pixel.subpixel = .pixel
            parabolic.subpixel = .parabolic
            // The cut acts on the intensity at the pixel of the maximum. The refinement follows it and keeps the order.
            let (peaks, funnel) = try BraggMaxima.findWithFunnel(in: correlation, rows: rows, columns: columns, options: pixel)
            guard let reference = funnel.relativeReferenceIntensity, reference > 0 else { return nil }
            let places = try BraggMaxima.find(in: correlation, rows: rows, columns: columns, options: parabolic)
            return zip(peaks, places).map { BraggPeak(row: $1.row, column: $1.column, intensity: $0.intensity / reference) }
        }
        let cut = options.minimumAbsoluteIntensity
        guard let partners = try relative(absolute: cut > 0 ? cut / 2 : cut) else { return nil }
        return Maxima(maxima: cut > 0 ? try relative(absolute: cut) ?? [] : partners, partners: partners)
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
