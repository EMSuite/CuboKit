import CuboCore
import CuboVirtual
import Foundation
import Testing
@testable import CuboBragg

/// The disk threshold measured from the scan (`BraggThreshold`): the rule on peak lists written out by hand and against its
/// definition evaluated threshold by threshold, and the whole way on planted scans whose noise and faintest disks are known.
@Suite struct BraggThresholdTests {
    typealias Neighbourhood = BraggThreshold.Neighbourhood

    static func peak(_ row: Double, _ column: Double, _ intensity: Double) -> BraggPeak {
        BraggPeak(row: row, column: column, intensity: intensity)
    }

    static func measure(_ judged: [Neighbourhood], given: Double = 0.005, settings: BraggThreshold.Settings = .init()) -> BraggThreshold {
        BraggThreshold.measure(judged, given: given, matchRadius: 1.5, settings: settings)
    }

    // MARK: The rule

    /// Twenty patterns, so one may hold an unrepeated maximum. The faintest that a second pattern holds decides.
    @Test func theSecondPatternWithAnUnrepeatedMaximumDecides() throws {
        let beam = Self.peak(30, 30, 1)
        let clean = Neighbourhood(pattern: [beam], neighbours: [[beam], [beam]])
        var judged = [Neighbourhood](repeating: clean, count: 20)
        judged[3].pattern.append(Self.peak(10, 10, 0.02))
        #expect(Self.measure(judged).value == 0.0003, "one pattern in twenty is allowed at any threshold")
        judged[7].pattern.append(Self.peak(40, 12, 0.004))
        judged[7].pattern.append(Self.peak(50, 12, 0.003))   // the same pattern again: it counts once
        let measured = Self.measure(judged)
        #expect(measured.value == 0.00401)
        let point = try measured.outcome.get()
        #expect(point.unrepeatedShare == 0.05 && point.disksPerPattern == 21.0 / 20)
        #expect(measured.atGivenThreshold == point.with(threshold: 0.005))
        #expect(measured.patternCount == 20)
    }

    /// A partner counts from half the threshold on, within the match radius, in either neighbour.
    @Test func aPartnerMayBeHalfAsBrightInEitherNeighbour() {
        func spans(_ neighbours: [[BraggPeak]]) -> [[Double]] {
            BraggThreshold.unrepeatedSpans(Neighbourhood(pattern: [Self.peak(10, 10, 0.004)], neighbours: neighbours), matchRadius: 1.5)
                .map { [$0.above, $0.upTo] }
        }
        #expect(spans([[], []]) == [[-.infinity, 0.004]])
        #expect(spans([[Self.peak(10, 11.4, 0.0021)], []]) == [])
        #expect(spans([[], [Self.peak(11.4, 10, 0.0021)]]) == [])
        #expect(spans([[Self.peak(8.7, 10, 0.0015)], [Self.peak(10, 10, 0.0019)]]) == [[0.0038, 0.004]])
        #expect(spans([[Self.peak(10, 11.6, 0.004)], [Self.peak(8.4, 10, 0.004)]]) == [[-.infinity, 0.004]])
    }

    /// Against the definition, evaluated by itself at every threshold that can matter, on random lists.
    @Test func theRuleIsItsDefinition() throws {
        var random = Seeded(state: 11)
        for _ in 0..<12 {
            let judged = (0..<60).map { _ -> Neighbourhood in
                func list() -> [BraggPeak] {
                    let n = Int.random(in: 0...12, using: &random)
                    return (0..<n).map { _ -> BraggPeak in
                        let level: Double = pow(10, Double.random(in: -3.8 ... -1.2, using: &random))
                        return Self.peak(Double.random(in: 0...9, using: &random), Double.random(in: 0...9, using: &random), level)
                    }
                }
                return Neighbourhood(pattern: list(), neighbours: [list(), list()])
            }
            func holdsUnrepeated(_ one: Neighbourhood, _ t: Double) -> Bool {
                one.pattern.contains { a in
                    a.intensity >= t && !one.neighbours.joined().contains { b in
                        b.intensity >= t / 2 && hypot(a.row - b.row, a.column - b.column) < 1.5
                    }
                }
            }
            func share(_ t: Double) -> Double { Double(judged.count { holdsUnrepeated($0, t) }) / 60 }
            var settings = BraggThreshold.Settings()
            settings.unrepeatedShare = 0.2
            settings.range = 0.0003...0.2
            let measured = Self.measure(judged, settings: settings)
            for point in measured.curve { #expect(point.unrepeatedShare == share(point.threshold)) }
            let value = try #require(measured.value)
            // Every maximum's own intensity and twice every possible partner's: the share changes nowhere else.
            let own = judged.flatMap { $0.pattern.map(\.intensity) }
            let partners = judged.flatMap { $0.neighbours.joined().map { 2 * $0.intensity } }
            let turns = (own + partners).filter { settings.range.contains($0) }
            #expect(turns.filter { $0 >= value }.allSatisfy { share($0) <= 0.2 })
            let below = try #require(own.filter { $0 < value }.max())
            #expect(share(below) > 0.2 || own.filter { $0 < value && share($0) > 0.2 }.max().map { $0 > value * 0.99 } == true)
        }
    }

    @Test func whatCannotBeMeasuredIsSaid() {
        let beam = Self.peak(30, 30, 1)
        let clean = Neighbourhood(pattern: [beam], neighbours: [[beam], [beam]])
        let few = Self.measure([Neighbourhood](repeating: clean, count: 19)), none = Self.measure([])
        #expect(few.outcome == .failure(.tooFewPatterns(19)) && few.curve.count == 41)
        #expect(few.atGivenThreshold == .init(threshold: 0.005, unrepeatedShare: 0, disksPerPattern: 1), "to compare with all the same")
        #expect(none.outcome == .failure(.tooFewPatterns(0)) && none.curve.isEmpty && none.atGivenThreshold == nil)
        let moving = Neighbourhood(pattern: [beam, Self.peak(10, 10, 0.2)], neighbours: [[beam], [beam]])
        let refused = Self.measure([Neighbourhood](repeating: moving, count: 40))
        #expect(refused.outcome == .failure(.aboveRange) && refused.value == nil)
        #expect(refused.curve.count == 41 && refused.curve.allSatisfy { $0.unrepeatedShare == 1 && $0.disksPerPattern == 2 })
        for why: BraggThreshold.Refusal in [.scanTooSmall, .tooFewPatterns(7), .aboveRange] {
            #expect(why.localizedDescription.hasPrefix("Bragg disk threshold: "))
        }
        #expect(BraggThreshold.Refusal.tooFewPatterns(7).localizedDescription.contains("only 7 patterns"))
    }

    /// A strong disk that both neighbours show at less than half its height is unrepeated only above the thresholds considered.
    @Test func whatHappensAboveTheRangeDoesNotCount() {
        let beam = Self.peak(30, 30, 1)
        let flickering = Neighbourhood(pattern: [beam, Self.peak(10, 10, 0.2)],
                                       neighbours: [[beam, Self.peak(10, 10, 0.09)], [beam, Self.peak(10, 10, 0.05)]])
        let measured = Self.measure([Neighbourhood](repeating: flickering, count: 40))
        #expect(measured.value == 0.0003 && measured.curve.allSatisfy { $0.unrepeatedShare == 0 })
        // Unrepeated from 0.02 up to 0.2, so at the highest threshold too.
        let above = Neighbourhood(pattern: [beam, Self.peak(10, 10, 0.2)], neighbours: [[beam, Self.peak(10, 10, 0.01)], [beam]])
        #expect(Self.measure([Neighbourhood](repeating: above, count: 40)).outcome == .failure(.aboveRange))
        // Unrepeated up to just below the highest: the value stays within the range.
        let below = Neighbourhood(pattern: [beam, Self.peak(10, 10, 0.029999)], neighbours: [[beam], [beam]])
        #expect(Self.measure([Neighbourhood](repeating: below, count: 40)).value == 0.03)
    }

    @Test func theMatchRadiusIsHalfTheProbeRadius() {
        #expect([nil, 1, 3, 4, 9].map(BraggThreshold.matchRadius) == [1.5, 1.5, 1.5, 2, 4.5])
    }

    @Test func theValueHasThreeDigitsAndIsRoundedUp() {
        #expect([0.0012, 0.0011999, 0.00999, 0.0099951, 0.0154321].map(BraggThreshold.justAbove) == [0.00121, 0.0012, 0.01, 0.01, 0.0155])
        for i in 1..<1000 {
            let value: Double = Double(i) / 100_000
            #expect(BraggThreshold.justAbove(value) > value && BraggThreshold.justAbove(value) <= value * 1.0101 + 1e-15, "\(value)")
        }
    }

    // MARK: The positions

    @Test(arguments: [(512, 512), (150, 150), (100, 100), (31, 8), (400, 5), (20, 20), (6, 6), (3, 3), (1, 300), (300, 1), (300, 2)],
          [600, 1, 7, Int.max])
    func thePositionsAreAnEvenGrid(scan: (Int, Int), count: Int) {
        let (rows, columns) = scan
        let places = BraggThreshold.positions(scanRows: rows, scanColumns: columns, patternCount: count)
        let step = columns >= 3 ? 1 : columns
        for p in places {
            #expect(p.before == p.at - step && p.after == p.at + step && p.before >= 0 && p.after < rows * columns)
            if columns >= 3 { #expect(p.before / columns == p.after / columns, "the same scan row") }
        }
        #expect(Set(places.map(\.at)).count == places.count, "no position twice")
        let all = columns >= 3 ? rows * (columns - 2) : columns * (rows - 2)
        let wanted = min(count, all)
        #expect(places.count >= wanted && (wanted < all || places.count == all), "\(places.count) of \(wanted)")
        if count == 600, all > 5_000 {
            #expect(places.count <= 640)
            // Four by four equal blocks of the scan hold about the same number each.
            var blocks = [Int](repeating: 0, count: 16)
            for p in places { blocks[(p.at / columns) * 4 / rows * 4 + (p.at % columns) * 4 / columns] += 1 }
            #expect(blocks.allSatisfy { (25...50).contains($0) }, "\(blocks)")
        }
    }

    @Test func aScanWithoutNeighboursIsRefused() async throws {
        #expect(BraggThreshold.positions(scanRows: 2, scanColumns: 2, patternCount: 600).isEmpty)
        let cube = try MemoryCube(shape: CubeShape(scanRows: 2, scanColumns: 2, detectorRows: 48, detectorColumns: 48),
                                  values: [Float](repeating: 1, count: 4 * 48 * 48))
        let measured = try await BraggThreshold.measure(in: cube, kernel: ScanResultTests.kernel(), options: ScanResultTests.options)
        #expect(measured.outcome == .failure(.scanTooSmall) && measured.patternCount == 0 && measured.curve.isEmpty)
    }

    // MARK: Planted scans

    static let size = 48, scanRows = 12, scanColumns = 28
    /// Three strong disks, and one that is `faint` of the beam. Grains are seven positions wide unless `grain` says otherwise, and the
    /// faint disk has another place in each of four.
    static let strong: [(Double, Double)] = [(10, 24), (38, 24), (24, 10)]
    static func faintPlace(column: Int, grain: Int = 7) -> (Double, Double) {
        [(12, 38), (36, 38), (24, 39), (35, 12)][column / grain % 4]
    }

    /// A scan of Gaussian disks (σ 1.5 px) on a flat background with counting noise: `counts` at the top of the beam, `background` and
    /// `faint` as shares of it. Every second pattern of a scan row is moved by `sway` pixels.
    static func scan(counts: Double, background: Double, faint: Double, grain: Int = 7, sway: Double = 0) throws -> MemoryCube {
        var random = Seeded(state: 5)
        var values: [Float] = []
        values.reserveCapacity(scanRows * scanColumns * size * size)
        for _ in 0..<scanRows {
            for column in 0..<scanColumns {
                var disks: [(Double, Double, Double)] = strong.map { ($0.0, $0.1, 0.1) }
                let place = faintPlace(column: column, grain: grain)
                let moved: Double = column % 2 == 0 ? 0 : sway
                disks += [(24, 24, 1), (place.0, place.1, faint)]
                for r in 0..<size {
                    for c in 0..<size {
                        var mean = background
                        for d in disks {
                            let dr = Double(r) - d.0 - moved, dc = Double(c) - d.1
                            mean += d.2 * exp(-(dr * dr + dc * dc) / 4.5)
                        }
                        mean *= counts
                        let angle = Double.random(in: 0..<(2 * Double.pi), using: &random)
                        let normal = sqrt(-2 * log(Double.random(in: Double.leastNonzeroMagnitude..<1, using: &random))) * cos(angle)
                        values.append(Float(max(0, mean + mean.squareRoot() * normal)))
                    }
                }
            }
        }
        return try MemoryCube(shape: CubeShape(scanRows: scanRows, scanColumns: scanColumns, detectorRows: size, detectorColumns: size), values: values)
    }

    /// A disk of the planted width less a wider one of the same sum, so that a flat background gives nothing.
    static func kernel() throws -> DetectorImage {
        func disk(_ variance: Double) -> [Double] {
            var v = [Double](repeating: 0, count: size * size)
            for r in 0..<size {
                for c in 0..<size {
                    let dr = Double(min(r, size - r)), dc = Double(min(c, size - c))
                    v[r * size + c] = exp(-(dr * dr + dc * dc) / (2 * variance))
                }
            }
            let sum = v.reduce(0, +)
            return v.map { $0 / sum }
        }
        return try DetectorImage(detectorRows: size, detectorColumns: size, values: zip(disk(2.25), disk(9)).map { $0 - $1 }, path: .cpu)
    }

    static var options: BraggDiskOptions {
        var o = BraggDiskOptions()
        o.edgeBoundary = 4; o.minimumPeakSpacing = 5; o.subpixel = .parabolic; o.correlationSigma = 1
        return o
    }

    /// Over the whole scan at one threshold: the share of patterns with a maximum where nothing was planted, and the share in
    /// which the faint disk is found.
    static func truth(_ cube: MemoryCube, at threshold: Double) async throws -> (withFalse: Double, faintFound: Double) {
        var o = options
        o.minimumRelativeIntensity = threshold
        let all = try await BraggDisks.detectAll(in: cube, kernel: kernel(), options: o)
        var withFalse = 0, found = 0
        for (k, peaks) in all.peaks.enumerated() {
            let place = faintPlace(column: k % scanColumns)
            func near(_ p: BraggPeak, _ q: (Double, Double)) -> Bool { hypot(p.row - q.0, p.column - q.1) < 2 }
            if peaks.contains(where: { near($0, place) }) { found += 1 }
            if peaks.contains(where: { p in !near(p, place) && !(strong + [(24, 24)]).contains { near(p, $0) } }) { withFalse += 1 }
        }
        return (Double(withFalse) / Double(all.peaks.count), Double(found) / Double(all.peaks.count))
    }

    /// Many counts: the faint disk is far above the noise and below py4DSTEM's 0.005, which loses it. Few counts: 0.005 is in the
    /// noise. The measured threshold is right for both. A few more than the 5 % of the patterns may hold a false
    /// maximum, because one can have another near its place in a neighbour by chance (LIMITS of the file header).
    @Test func theMeasuredThresholdKeepsFaintDisksAndLeavesTheNoise() async throws {
        let bright = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        let low = try await BraggThreshold.measure(in: bright, kernel: Self.kernel(), options: Self.options)
        let t = try #require(low.value)
        let atLow = try await Self.truth(bright, at: t), fixed = try await Self.truth(bright, at: 0.005)
        #expect(t > 0.0004 && t < 0.002 && atLow.faintFound == 1 && fixed.faintFound < 0.2, "\(t) \(atLow) \(fixed)")
        #expect(atLow.withFalse < 0.08, "\(t) \(atLow)")

        let dim = try Self.scan(counts: 300, background: 0.05, faint: 0.05)
        let high = try await BraggThreshold.measure(in: dim, kernel: Self.kernel(), options: Self.options)
        let u = try #require(high.value)
        let atHigh = try await Self.truth(dim, at: u), noisy = try await Self.truth(dim, at: 0.005)
        #expect(u > 0.005 && atHigh.withFalse < 0.08 && noisy.withFalse > 0.5, "\(u) \(atHigh) \(noisy)")
        #expect(atHigh.faintFound == 1)
        #expect(try #require(high.atGivenThreshold).unrepeatedShare > 0.5)

        // All positions with two neighbours, and again the same.
        #expect(low.patternCount == 12 * 26)
        #expect(try await BraggThreshold.measure(in: bright, kernel: Self.kernel(), options: Self.options) == low)
        // The other precision, whose maxima agree to about 1e-5 of the beam.
        var single = Self.options
        single.precision = .single
        let again = try #require(try await BraggThreshold.measure(in: bright, kernel: Self.kernel(), options: single).value)
        #expect(abs(again - t) < 0.02 * t, "\(again) against \(t)")
    }

    /// In grains two positions wide every pattern has its disks in one neighbour only, once before and once after it. In grains
    /// of one position it has them in none, and the faint disk is lost (LIMITS of the file header).
    @Test func oneNeighbourInTheGrainIsEnough() async throws {
        let pairs = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004, grain: 2)
        let t = try #require(try await BraggThreshold.measure(in: pairs, kernel: Self.kernel(), options: Self.options).value)
        #expect(t > 0.0004 && t < 0.002, "\(t)")
        let singles = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004, grain: 1)
        let u = try #require(try await BraggThreshold.measure(in: singles, kernel: Self.kernel(), options: Self.options).value)
        #expect(u > 0.0035, "\(u)")
    }

    /// Patterns that move by 2 px from one position to the next need the probe radius to be recognised.
    @Test func theProbeRadiusSetsHowFarADiskMayMove() async throws {
        let swaying = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004, sway: 2)
        let unknown = try await BraggThreshold.measure(in: swaying, kernel: Self.kernel(), options: Self.options)
        #expect(unknown.outcome == .failure(.aboveRange))
        let t = try #require(try await BraggThreshold.measure(in: swaying, kernel: Self.kernel(), options: Self.options, probeRadius: 5).value)
        #expect(t > 0.0004 && t < 0.003, "\(t)")
    }

    /// `atGivenThreshold` counts what `detectAll` finds at that cut, below the range and at 0 (no cut) too.
    @Test(arguments: [0, 0.00005, 0.005])
    func theGivenCutIsJudgedAsItIs(cut: Double) async throws {
        let cube = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        var o = Self.options
        o.minimumRelativeIntensity = cut
        let point = try #require(try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: o).atGivenThreshold)
        let all = try await BraggDisks.detectAll(in: cube, kernel: Self.kernel(), options: o)
        let inside = all.peaks.enumerated().filter { (1..<Self.scanColumns - 1).contains($0.offset % Self.scanColumns) }
        let disks = inside.reduce(0) { $0 + $1.element.count }
        #expect(point.threshold == cut && abs(point.disksPerPattern - Double(disks) / Double(inside.count)) < 1e-9)
        #expect(cut == 0.005 ? point.unrepeatedShare == 0 : point.unrepeatedShare == 1, "\(point)")
    }

    /// An absolute cut in the middle of a disk's scatter: half of it is enough for the neighbour.
    @Test func theAbsoluteCutLeavesPartnersToo() async throws {
        let dim = try Self.scan(counts: 300, background: 0.05, faint: 0.05)
        let all = try await BraggDisks.detectAll(in: dim, kernel: Self.kernel(), options: Self.options)
        let faint = all.peaks.enumerated().compactMap { k, peaks -> Double? in
            let place = Self.faintPlace(column: k % Self.scanColumns)
            return peaks.first { hypot($0.row - place.0, $0.column - place.1) < 2 }?.intensity
        }.sorted()
        var o = Self.options
        o.minimumAbsoluteIntensity = faint[faint.count / 2]
        let measured = try await BraggThreshold.measure(in: dim, kernel: Self.kernel(), options: o)
        #expect(measured.value != nil, "\(measured.outcome)")
        // The absolute cut holds for the patterns judged: beam, three strong disks and the faint one in half of them.
        let disks = try #require(measured.curve.first).disksPerPattern
        #expect(disks > 4.3 && disks < 4.7, "\(disks)")
    }

    /// Batches of one judged pattern give the same as one batch, the progress ends at 1, and nothing runs on the main thread.
    @MainActor @Test func batchesProgressAndThreads() async throws {
        let cube = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        let here = ThresholdLog()
        here.sawThread()
        #expect(here.touchedMain, "the log knows the main thread when it sees it")
        let log = ThresholdLog()
        let whole = try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: Self.options,
                                                     isCancelled: { log.sawThread(); return false }, progress: { log.report($0) })
        #expect(log.seen == [1] && !log.touchedMain)
        let small = ThresholdLog()
        let parts = try await BraggThreshold.measured(cube, Self.kernel(), Self.options, nil, .init(), batchBytes: 1,
                                                      { false }, { small.report($0) })
        #expect(parts == whole && small.seen.count == whole.patternCount && small.seen.last == 1)
        #expect(zip(small.seen, small.seen.dropFirst()).allSatisfy { $0 < $1 })
    }

    /// Part of the positions on a grid, each pattern read once although neighbours are shared, in many batches too.
    @Test(arguments: [1, 48 * 48 * 4 * 3 * 50])
    func eachPatternIsReadOnce(batchBytes: Int) async throws {
        let source = CountingSource(try Self.scan(counts: 1e4, background: 0.002, faint: 0.004))
        var settings = BraggThreshold.Settings()
        settings.patternCount = 200
        let measured = try await BraggThreshold.measured(source, Self.kernel(), Self.options, nil, settings, batchBytes: batchBytes)
        #expect(measured.patternCount >= 200 && measured.patternCount < 12 * 26)
        let places = BraggThreshold.positions(scanRows: Self.scanRows, scanColumns: Self.scanColumns, patternCount: 200)
        let needed = Set(places.flatMap { [$0.before, $0.at, $0.after] })
        #expect(await source.reads.sorted() == needed.sorted())
    }

    /// Relative to the second brightest, or to the brightest away from the beam (both a tenth of it): ten times the threshold.
    @Test func theReferenceIsTheOptionsOwn() async throws {
        let cube = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        let t = try #require(try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: Self.options).value)
        for change: (inout BraggDiskOptions) -> Void in [{ $0.relativeToPeak = 1 }, { $0.relativeReferenceMinimumRadius = 5 }] {
            var o = Self.options
            change(&o)
            let u = try #require(try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: o).value)
            #expect(u > 8 * t && u < 12 * t, "\(u) against \(t)")
        }
    }

    @Test func aCancelledTaskStops() async throws {
        let cube = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        let task = Task { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: Self.options)
                return false
            } catch is CancellationError { return true } catch { return false }
        }
        #expect(await task.value)
    }

    /// A blank frame is not judged, nor are the two beside it, which have one neighbour left.
    @Test func blankFramesAreLeftOut() async throws {
        let cube = try Self.scan(counts: 1e4, background: 0.002, faint: 0.004)
        var values = cube.values
        let n = Self.size * Self.size
        let blank = [Float](repeating: 0, count: n)
        for k in stride(from: 1, to: Self.scanRows * Self.scanColumns, by: 14) { values.replaceSubrange(k * n..<(k + 1) * n, with: blank) }
        let holed = try MemoryCube(shape: cube.shape, values: values)
        let measured = try await BraggThreshold.measure(in: holed, kernel: Self.kernel(), options: Self.options)
        let whole = try await BraggThreshold.measure(in: cube, kernel: Self.kernel(), options: Self.options)
        #expect(whole.patternCount == 12 * 26 && measured.patternCount == 12 * (26 - 5))
        let a = try #require(measured.value), b = try #require(whole.value)
        #expect(abs(a - b) < 0.3 * b, "\(a) against \(b)")
    }

    @Test func badSettingsAndACancelledCallThrow() async throws {
        let cube = try ScanResultTests.cube()
        for change: (inout BraggThreshold.Settings) -> Void in [
            { $0.unrepeatedShare = 0 }, { $0.unrepeatedShare = 1 }, { $0.unrepeatedShare = .nan }, { $0.patternCount = 0 },
            { $0.range = 0...0.03 }, { $0.range = 0.001...(.infinity) }
        ] {
            var settings = BraggThreshold.Settings()
            change(&settings)
            await #expect(throws: CuboBraggError.self) {
                try await BraggThreshold.measure(in: cube, kernel: ScanResultTests.kernel(), options: ScanResultTests.options, settings: settings)
            }
        }
        for radius in [0, -2, Double.nan, .infinity] {
            await #expect(throws: CuboBraggError.self) {
                try await BraggThreshold.measure(in: cube, kernel: ScanResultTests.kernel(), options: ScanResultTests.options, probeRadius: radius)
            }
        }
        await #expect(throws: CancellationError.self) {
            try await BraggThreshold.measure(in: cube, kernel: ScanResultTests.kernel(), options: ScanResultTests.options, isCancelled: { true })
        }
        await #expect(throws: CuboBraggError.self) {
            let small = try DetectorImage(detectorRows: 8, detectorColumns: 8, values: [Double](repeating: 0, count: 64), path: .cpu)
            return try await BraggThreshold.measure(in: cube, kernel: small)
        }
    }
}

/// A cube that notes which patterns are read.
private actor CountingSource: CubeSource {
    let cube: MemoryCube
    nonisolated let shape: CubeShape
    private(set) var reads: [Int] = []
    init(_ cube: MemoryCube) { self.cube = cube; shape = cube.shape }
    func readPattern(row: Int, column: Int) async throws -> DiffractionPattern {
        reads.append(row * shape.scanColumns + column)
        return try await cube.readPattern(row: row, column: column)
    }
    func readScanTile(rows: Range<Int>) async throws -> ScanTile { try await cube.readScanTile(rows: rows) }
}

private final class ThresholdLog: @unchecked Sendable {
    private let lock = NSLock()
    private var fractions: [Double] = [], onMain = false
    /// `Thread.isMainThread` is false for the main actor's work under Swift Testing on Linux, so the main queue is marked.
    private static let mark: DispatchSpecificKey<Bool> = {
        let key = DispatchSpecificKey<Bool>()
        DispatchQueue.main.setSpecific(key: key, value: true)
        return key
    }()
    var seen: [Double] { lock.withLock { fractions } }
    var touchedMain: Bool { lock.withLock { onMain } }
    func sawThread() {
        let main = Thread.isMainThread || DispatchQueue.getSpecific(key: Self.mark) == true
        lock.withLock { onMain = onMain || main }
    }
    func report(_ f: Double) { sawThread(); lock.withLock { fractions.append(f) } }
}

private extension BraggThreshold.Point {
    func with(threshold: Double) -> Self { Self(threshold: threshold, unrepeatedShare: unrepeatedShare, disksPerPattern: disksPerPattern) }
}

/// SplitMix64: the same scans on every run.
private struct Seeded: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
