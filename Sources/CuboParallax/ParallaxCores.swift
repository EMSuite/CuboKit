import Foundation

/// The cores a pass is spread over. Every element of a result is added up by one worker, in the order of a plain loop, so the results
/// have the same bits whatever the number of workers.
enum ParallaxCores {
    /// A fixed number of workers in place of the machine's, for the tests that show that it does not matter.
    @TaskLocal static var fixed: Int?

    static var count: Int { max(fixed ?? ProcessInfo.processInfo.activeProcessorCount, 1) }

    /// Calls `body` with `0..<length` cut into a strip for every core, concurrently, and returns when all are done.
    static func strips(_ length: Int, _ body: @Sendable (Range<Int>) -> Void) {
        let parts = min(count, max(length, 1))
        DispatchQueue.concurrentPerform(iterations: parts) { part in
            body(length * part / parts ..< length * (part + 1) / parts)
        }
    }

    /// The images of a batch: two for every core, fewer (at least one) where the batch would take more than `limit` bytes. Each image
    /// holds `kept` bytes until the end of the batch, and `working` bytes more while a core is at it.
    static func batchSize(kept: Int, working: Int, limit: Int = 256 << 20) -> Int {
        let cores = count
        let running = limit / max(kept + working, 1)                      // as many as fit while every one of them is running
        guard running >= cores else { return max(running, 1) }
        guard kept > 0 else { return 2 * cores }                          // images that wait cost nothing
        return min((limit - cores * working) / kept, 2 * cores)           // at least `cores`: that many fit with both
    }

    /// `make(i)` for the images `0..<images` side by side, a batch at a time (``batchSize(kept:working:limit:)``), and
    /// `use(batch, results)` with their results after each batch. `check` is called on the caller's thread before each batch and stops
    /// the pass by throwing.
    static func batches<Made: Sendable>(_ images: Int, kept: Int, working: Int, check: () throws -> Void, make: @Sendable (Int) -> Made,
                                        use: (Range<Int>, [Made]) -> Void) throws {
        let size = batchSize(kept: kept, working: working)
        var first = 0
        while first < images {
            try check()
            let batch = first..<min(first + size, images)
            var made = [Made?](repeating: nil, count: batch.count)
            made.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let out = buffer.baseAddress!        // each slot is written by its own iteration
                DispatchQueue.concurrentPerform(iterations: batch.count) { slot in (out + slot).pointee = make(batch.lowerBound + slot) }
            }
            use(batch, made.map { $0! })
            first = batch.upperBound
        }
    }
}
