import Foundation
import Testing
@testable import CuboCore

// The cube edits and the hot pixel filter take `isCancelled` and `progress` (CuboKit#93), and the long passes run away from the
// caller's actor and Swift's cooperative threads.

final class PassLog: @unchecked Sendable {
    private let lock = NSLock()
    private var asked = 0
    private var fractions: [Double] = []
    private var main = false
    func ask() -> Int { lock.withLock { asked += 1; return asked } }
    func report(_ f: Double) { lock.withLock { fractions.append(f) } }
    func sawThread() { let onMain = Thread.isMainThread; lock.withLock { main = main || onMain } }
    var questions: Int { lock.withLock { asked } }
    var seen: [Double] { lock.withLock { fractions } }
    var touchedMain: Bool { lock.withLock { main } }
}

@Suite struct EditCancelAndProgressTests {
    typealias Edit = @Sendable (_ cancel: @escaping @Sendable () -> Bool, _ progress: @escaping @Sendable (Double) -> Void) async throws -> MemoryCube

    private func cube() throws -> MemoryCube {
        let shape = try CubeShape(scanRows: 4, scanColumns: 4, detectorRows: 6, detectorColumns: 8)
        return try MemoryCube(shape: shape, values: (0..<shape.elementCount).map { Float(($0 * 7) % 23) })
    }

    private func edits(_ c: MemoryCube) -> [(String, Edit)] {
        let mask = (0..<48).map { $0 == 9 }
        return [
            ("swapScanAndDetector", { try await CubeEditing.swapScanAndDetector(of: c, isCancelled: $0, progress: $1).cube }),
            ("swapScanAxes", { try await CubeEditing.swapScanAxes(of: c, isCancelled: $0, progress: $1).cube }),
            ("swapDetectorAxes", { try await CubeEditing.swapDetectorAxes(of: c, isCancelled: $0, progress: $1).cube }),
            ("binScan", { try await CubeEditing.binScan(of: c, by: 2, isCancelled: $0, progress: $1).cube }),
            ("thinScan", { try await CubeEditing.thinScan(of: c, by: 2, isCancelled: $0, progress: $1).cube }),
            ("padDetector", { try await CubeEditing.padDetector(of: c, .factor(rows: 2, columns: 2), isCancelled: $0, progress: $1).cube }),
            ("resampleDetector", { try await CubeEditing.resampleDetector(of: c, .factor(rows: 2, columns: 2), isCancelled: $0, progress: $1).cube }),
            ("medianFilterMaskedPixels", { try await CubeEditing.medianFilterMaskedPixels(of: c, mask: mask, isCancelled: $0, progress: $1).cube }),
        ]
    }

    @Test func everyEditReportsAndStops() async throws {
        let c = try cube()
        for (name, run) in edits(c) {
            let log = PassLog()
            _ = try await run({ _ = log.ask(); return false }, { log.report($0) })
            #expect(log.seen.last == 1, "\(name): ends at 1 (\(log.seen))")
            #expect(zip(log.seen, log.seen.dropFirst()).allSatisfy { $0 <= $1 }, "\(name): monotone")
            #expect(log.questions >= 2, "\(name): asked before the pass and in it")
            let stopped = PassLog()
            await #expect(throws: CancellationError.self, "\(name)") { _ = try await run({ stopped.ask() > 1 }, { stopped.report($0) }) }
            #expect(stopped.questions == 2 && stopped.seen.isEmpty, "\(name): stopped at the first tile")
        }
    }

    @Test func hotPixelFilterReportsAndStops() throws {
        let c = try cube()
        let log = PassLog()
        let a = try HotPixelFilter.filter(c, threshold: 0.5, isCancelled: { _ = log.ask(); return false }, progress: { log.report($0) })
        #expect(log.seen.last == 1 && log.questions >= 1)
        #expect(zip(log.seen, log.seen.dropFirst()).allSatisfy { $0 <= $1 })
        let b = try HotPixelFilter.filter(c, threshold: 0.5)
        #expect(a.mask == b.mask)
        #expect(throws: CancellationError.self) { _ = try HotPixelFilter.filter(c, threshold: 0.5, isCancelled: { true }) }
    }

    @MainActor @Test func passesLeaveTheMainThread() async throws {
        let log = PassLog()
        let c = try cube()
        _ = try await CubeEditing.swapScanAxes(of: c, progress: { _ in log.sawThread() })
        _ = try await CubeEditing.resampleDetectorFourier(of: c, .scale(2), progress: { _ in log.sawThread() })
        #expect(!log.touchedMain)
    }

    @Test func aCancelledTaskStopsAnEdit() async throws {
        let c = try cube()
        let task = Task { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            do { _ = try await CubeEditing.swapScanAxes(of: c); return false } catch is CancellationError { return true } catch { return false }
        }
        #expect(await task.value)
    }

    @Test func aLongPassLeavesTheCooperativeThreadsFree() async throws {
        // As many passes as cores, each holding its thread until an ordinary task has run. On the cooperative pool they hold every
        // thread and that task never starts.
        let gate = Gate()
        let cores = ProcessInfo.processInfo.activeProcessorCount
        let passes = (0..<cores).map { _ in Task { try await withInterruption(nil) { gate.wait(seconds: 10) } } }
        await Task.detached { gate.open() }.value
        for p in passes { #expect(try await p.value, "a pass waited in vain for an ordinary task") }
    }
}

private final class Gate: @unchecked Sendable {
    private let condition = NSCondition()
    private var isOpen = false
    func open() { condition.withLock { isOpen = true; condition.broadcast() } }
    func wait(seconds: Double) -> Bool {
        condition.lock(); defer { condition.unlock() }
        let end = Date().addingTimeInterval(seconds)
        while !isOpen { if !condition.wait(until: end) { return isOpen } }
        return true
    }
}
