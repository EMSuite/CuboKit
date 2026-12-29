//
//  Interruption.swift
//  How the long passes run and how they learn that the caller wants to stop. The public entry points take `isCancelled:` (a
//  closure, as `RotationSolver.curve(_:anglesDegrees:criterion:transpose:isCancelled:)` does) and hand it to the passes below them
//  through a task-local value, so every pass asks it before each tile without a parameter on every internal function.
//

import Foundation

enum Interruption {
    @TaskLocal static var isCancelled: (@Sendable () -> Bool)?
}

/// Throws `CancellationError` when the task is cancelled or the caller's `isCancelled` answers true (asked before each tile).
package func checkInterrupted() throws {
    try Task.checkCancellation()
    if Interruption.isCancelled?() == true { throw CancellationError() }
}

/// Runs `body` on ``HeavyWorkExecutor`` with `isCancelled` consulted by every pass inside it; an already cancelled caller throws
/// before any work. Without an `isCancelled` of its own a nested call keeps the outer one.
@concurrent
package func withInterruption<T: Sendable>(_ isCancelled: (@Sendable () -> Bool)?,
                                           _ body: @Sendable () async throws -> T) async throws -> T {
    try await withTaskExecutorPreference(HeavyWorkExecutor.shared) {
        guard let isCancelled else { return try await body() }
        if isCancelled() { throw CancellationError() }
        return try await Interruption.$isCancelled.withValue(isCancelled) { try await body() }
    }
}

/// Runs the kit's long passes on Dispatch's global queues instead of Swift's cooperative pool. A pass spreads each tile over the
/// cores with `DispatchQueue.concurrentPerform` and so holds its thread until the tile is done; the cooperative pool has one
/// thread per core and every other task of the app waits for it, whereas Dispatch starts another thread. It also takes the
/// work off the caller's actor (the main one, say). The work, its order and its results are the same on either.
package final class HeavyWorkExecutor: TaskExecutor {
    package static let shared = HeavyWorkExecutor()

    package func enqueue(_ job: consuming ExecutorJob) {
        let job = UnownedJob(job)
        DispatchQueue.global(qos: Self.quality(of: job.priority)).async {
            job.runSynchronously(on: self.asUnownedTaskExecutor())
        }
    }

    static func quality(of priority: JobPriority) -> DispatchQoS.QoSClass {
        switch TaskPriority(priority) ?? .medium {
        case TaskPriority.high...: .userInitiated
        case TaskPriority.medium...: .default
        case TaskPriority.low...: .utility
        default: .background
        }
    }
}
