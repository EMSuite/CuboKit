@testable import CuboEmbedding
import Testing

// Extents whose product overflows Int, and counts whose matrices no memory holds. They stopped the program before (CuboKit#91).

@Suite struct RefusedSizeTests {
    private let huge = Int.max / 2 + 1       // twice this overflows Int

    @Test func featureMatrix() {
        #expect(throws: FeaturizationError.self) { _ = try FeatureMatrix(rows: huge, columns: 2, values: []) }
        #expect(throws: FeaturizationError.self) { _ = try FeatureMatrix(rows: 2, columns: huge, values: []) }
    }

    @Test func featurization() throws {
        let features = try FeatureMatrix(rows: 2, columns: 1, values: [1, 2])
        #expect(throws: FeaturizationError.self) { _ = try Featurization(features: features, scanRows: huge, scanColumns: 2) }
        #expect(throws: FeaturizationError.self) {
            _ = try Featurization.classPatterns(weights: features, patterns: [], pixelCount: huge, threshold: 0)
        }
    }

    @Test func gaussianMixture() throws {
        #expect(throws: FeaturizationError.self) { _ = try GaussianMixture.fit([1, 2], rows: huge, columns: 2, components: 1, seed: 0) }
        let model = try GaussianMixture.fit([0, 0, 1, 2, 3, 1, 4, 4], rows: 4, columns: 2, components: 1, seed: 0).model
        #expect(throws: FeaturizationError.self) { _ = try model.probabilities(of: [], rows: huge) }
        #expect(throws: FeaturizationError.self) { _ = try model.bic(of: [], rows: huge) }
    }

    @Test func nmf() {
        #expect(throws: FeaturizationError.self) { _ = try NMF.fit([1], rows: huge, columns: 2, components: 1) }
        for components in [1 << 31, Int.max] {
            #expect(throws: FeaturizationError.self) { _ = try NMF.fit([1, 2, 3, 4], rows: 2, columns: 2, components: components) }
        }
    }

    @Test func kMeans() {
        #expect(throws: EmbeddingError.self) { _ = try KMeans.fit([1], rows: huge, columns: 2, initialCentroids: [0, 0]) }
        #expect(throws: EmbeddingError.self) { _ = try KMeans.fitSeeded([1], rows: huge, columns: 2, groups: 1, seed: 0) }
    }

    @Test func pca() throws {
        #expect(throws: EmbeddingError.self) { _ = try PCA.fit([1], rows: huge, columns: 2, components: 1) }
        let result = try PCA.fit([0, 0, 1, 2, 3, 1], rows: 3, columns: 2, components: 1)
        #expect(throws: EmbeddingError.self) { _ = try PCA.transform([], rows: huge, result: result) }
        for columns in [1 << 31, 1 << 32] {
            #expect(throws: EmbeddingError.self) { _ = try PCACovarianceAccumulator(columns: columns) }
        }
        var accumulator = try PCACovarianceAccumulator(columns: 2)
        #expect(throws: EmbeddingError.self) { try accumulator.add([Double](), rows: huge) }
        #expect(throws: EmbeddingError.self) { try accumulator.add([Float](), rows: huge) }
        #expect(accumulator.count == 0)
        var signs = PCASignResolver(result: result)
        #expect(throws: EmbeddingError.self) { try signs.add([Double](), rows: huge, firstRow: 0) }
        #expect(throws: EmbeddingError.self) { try signs.add([Float](), rows: huge, firstRow: 0) }
    }

    /// The covariance of so many columns fits in no memory; the data itself are two or four short rows.
    @Test func covarianceMemory() {
        let columns = 1 << 20
        let two = [Double](repeating: 1, count: 2 * columns)
        for variant in [PCA.Variant.scikitLearn, .diffractionEmbeddingApp] {
            #expect(throws: EmbeddingError.self) { _ = try PCA.fit(two, rows: 2, columns: columns, components: 1, variant: variant) }
        }
        for type in [GaussianMixture.CovarianceType.full, .tied] {
            #expect(throws: FeaturizationError.self) {
                _ = try GaussianMixture.fit(two, rows: 2, columns: columns, components: 1, covarianceType: type, seed: 0)
            }
        }
        #expect(isAllocatable(rows: 4, columns: 4, matrices: 2, physicalMemory: 512))
        #expect(!isAllocatable(rows: 4, columns: 4, matrices: 2, physicalMemory: 511))
        #expect(!isAllocatable(rows: Int.max, columns: 2) && !isAllocatable(rows: Int.max, columns: 1, matrices: 2))
    }

    @Test func diffractionFeatures() {
        #expect(throws: EmbeddingError.self) {
            _ = try DiffractionFeatures.binnedVector(pattern: [1], rows: huge, columns: 2, binnedSize: 8)
        }
        for cells in [1 << 32, 1 << 21] {
            #expect(throws: EmbeddingError.self) {
                _ = try DiffractionFeatures.binnedVector(pattern: [1, 2, 3, 4], rows: 2, columns: 2, binnedSize: cells)
            }
        }
        [Float(1)].withUnsafeBufferPointer { pattern in
            #expect(throws: EmbeddingError.self) {
                _ = try DiffractionFeatures.binnedVector(pattern: pattern, rows: huge, columns: 2, binnedSize: 8)
            }
        }
    }
}
