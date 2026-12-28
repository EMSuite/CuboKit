import CuboEmbedding
import Foundation
import Testing

// The caller's `memoryLimit` for the matrices of PCA, NMF and the Gaussian mixture (EMSuite plan 2.16).

@Suite struct MemoryLimitTests {
    private let x = (0..<24).map { Double(($0 * 7) % 11) }       // 8 rows of 3 features

    @Test func pca() {
        for variant in [PCA.Variant.scikitLearn, .diffractionEmbeddingApp] {
            #expect(throws: Never.self) { try PCA.fit(x, rows: 8, columns: 3, components: 1, variant: variant, memoryLimit: 72) }
            #expect(throws: EmbeddingError.self) { try PCA.fit(x, rows: 8, columns: 3, components: 1, variant: variant, memoryLimit: 71) }
        }
        #expect(throws: Never.self) { try PCACovarianceAccumulator(columns: 3, memoryLimit: 72) }
        for limit in [71, 0, -1, Int.min] { #expect(throws: EmbeddingError.self) { try PCACovarianceAccumulator(columns: 3, memoryLimit: limit) } }
    }

    @Test func nmf() {
        // The larger factor, W: 8 rows of 2 components.
        #expect(throws: Never.self) { try NMF.fit(x, rows: 8, columns: 3, components: 2, maxIterations: 1, memoryLimit: 128) }
        #expect(throws: FeaturizationError.self) { try NMF.fit(x, rows: 8, columns: 3, components: 2, maxIterations: 1, memoryLimit: 127) }
    }

    @Test func gaussianMixture() {
        // The responsibilities take 8 x k Doubles; the covariances k x 9, 9 or k x 3.
        for (type, components, bytes) in [(GaussianMixture.CovarianceType.full, 1, 72), (.full, 2, 144), (.tied, 1, 72), (.diag, 2, 128), (.spherical, 1, 64)] {
            func fit(_ limit: Int) throws -> GaussianMixture.Fit {
                try GaussianMixture.fit(x, rows: 8, columns: 3, components: components, covarianceType: type, seed: 0, maxIterations: 2, memoryLimit: limit)
            }
            #expect(throws: Never.self, "\(type)") { try fit(bytes) }
            #expect(throws: FeaturizationError.self, "\(type)") { try fit(bytes - 1) }
        }
    }

    /// Without a limit each keeps to half of the memory, and the refusal says so.
    @Test func theDefaultIsHalfOfTheMemory() {
        let half = String(format: "%.1f GB", Double(ProcessInfo.processInfo.physicalMemory / 2) / 1e9), columns = 1 << 20
        let two = [Double](repeating: 1, count: 2 * columns)
        let runs: [() throws -> Void] = [
            { _ = try PCACovarianceAccumulator(columns: columns) }, { _ = try PCA.fit(two, rows: 2, columns: columns, components: 1) },
            { _ = try NMF.fit([1, 2, 3, 4], rows: 2, columns: 2, components: 1 << 40) }, { _ = try GaussianMixture.fit(two, rows: 2, columns: columns, components: 1, seed: 0) },
        ]
        for run in runs {
            let refused = #expect(throws: (any Error).self) { try run() }
            #expect("\(refused!)".contains("in the \(half) "), "\(refused!)")
        }
    }
}
