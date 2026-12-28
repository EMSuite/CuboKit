# ``CuboEmbedding``

CPU principal component analysis, k-means, NMF and Gaussian mixtures, with scikit-learn behaviour as the primary API,
and py4DSTEM's featurization on top of them.

Use ``PCA/fit(_:rows:columns:components:variant:memoryLimit:)`` and ``KMeans/fit(_:rows:columns:initialCentroids:maxIterations:tolerance:isCancelled:)``
for scikit-learn 1.4.2 conventions. ``PCA/Variant/diffractionEmbeddingApp``, ``KMeans/fitSeeded(_:rows:columns:groups:seed:maxIterations:isCancelled:)``
and ``DiffractionFeatures`` reproduce 4DSTEM Studio's diffraction-embedding numerics as named options.
Settings and presentation are the caller's.

For data too large to hold, ``PCACovarianceAccumulator`` streams the mean and covariance block by block,
``PCA/fit(covariance:count:mean:components:)`` fits from it, and ``PCASignResolver`` gives the components scikit-learn's
signs from a second pass. ``DiffractionFeatures/binnedVector(pattern:rows:columns:binnedSize:implementation:)`` has an
Accelerate implementation, and ``KMeans`` takes an `isCancelled` closure.

``Featurization`` is py4DSTEM's `process/classification/featurization.py` on a ``FeatureMatrix`` (one row per scan
position): PCA, iterative NMF, Gaussian mixtures, scaling, feature reduction and class patterns. It rests on ``NMF`` and
``GaussianMixture`` (scikit-learn 1.9.1) and on ``NumPyRandomState``, NumPy's legacy `RandomState`, bit identical, so
seeded runs match py4DSTEM's. What is not ported is listed in <doc:Scope>.

## Topics

### Essentials

- <doc:Clustering-patterns>
- <doc:Scope>

### Principal components and k-means

- ``PCA``
- ``PCAResult``
- ``KMeans``
- ``KMeansResult``
- ``EmbeddingError``

### Streamed PCA

- ``PCACovarianceAccumulator``
- ``PCASignResolver``
- ``PCA/fit(covariance:count:mean:components:)``
- ``PCA/fit(_:components:)``

### Features

- ``DiffractionFeatures``
- ``DiffractionFeatures/Implementation``

### Featurization

- ``Featurization``
- ``FeatureMatrix``
- ``FeatureReduction``
- ``FeaturizationNMFResult``
- ``FeaturizationError``

### NMF and Gaussian mixtures

- ``NMF``
- ``GaussianMixture``
- ``NumPyRandomState``
