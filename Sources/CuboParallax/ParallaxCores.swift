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

    /// `make(i)` for the images `0..<count` side by side, a batch at a time, and `use(batch, results)` with their results after each
    /// batch. A batch is two images for every core, fewer when `bytesPerImage` would take it past 256 MB. `check` is called on the
    /// caller's thread before each batch and stops the pass by throwing.
    static func batches<Made: Sendable>(_ images: Int, bytesPerImage: Int, check: () throws -> Void, make: @Sendable (Int) -> Made,
                                        use: (Range<Int>, [Made]) -> Void) throws {
        let size = min(2 * count, max((256 << 20) / max(bytesPerImage, 1), 1))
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
