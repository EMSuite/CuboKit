import Foundation
import Testing
@testable import CuboEmbedding

// Draws NumPy raises on; they trapped or answered an index outside the list before (CuboKit#91).

@Suite struct RandomStateRefusalTests {
    @Test func randintBounds() throws {
        var r = NumPyRandomState(seed: 1), untouched = NumPyRandomState(seed: 1)
        for bound in [0, -1, (1 << 32) + 1, Int.max] {
            #expect(throws: FeaturizationError.self) { _ = try r.randint(bound) }
        }
        #expect(r.nextUInt32() == untouched.nextUInt32(), "a refused draw consumes nothing")
    }

    @Test func choiceProbabilities() throws {
        var r = NumPyRandomState(seed: 1), untouched = NumPyRandomState(seed: 1)
        for p in [[], [0, 0], [.nan, 1], [1, -0.5], [.infinity, 1], [.greatestFiniteMagnitude, .greatestFiniteMagnitude]] as [[Double]] {
            #expect(throws: FeaturizationError.self, "\(p)") { _ = try r.choice(probabilities: p) }
        }
        #expect(r.nextUInt32() == untouched.nextUInt32(), "a refused draw consumes nothing")
        for _ in 0..<50 { #expect(try r.choice(probabilities: [0, 1, 0]) == 1) }
    }
}
