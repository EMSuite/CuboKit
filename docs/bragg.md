# Bragg disk detection

`CuboBragg` is the numeric core of disk detection: py4DSTEM's `find_Bragg_disks` for one pattern, a stack or a cube, on the
CPU in Double, or (opt in, `BraggDiskOptions.precision = .single`) in Float32 on Accelerate. Rows and columns, never x and y: py4DSTEM's `qx` is the row. Probe kernels come from CuboVirtual
(`ProbeKernel`, corner-centred); nothing here builds a kernel, controls a UI, validates a user interface, records
provenance or schedules tiles beyond `ScanTiling`.

## The definition

For a pattern `P` and a corner-centred kernel `K` (py4DSTEM's `template`):

1. optional `sigma_dp` Gaussian smoothing of `P` (scipy `gaussian_filter`, mode `reflect`);
2. `m = FFT2(P) · conj(FFT2(K))`; `cc = |m|^p · exp(i arg m)` (`cc = m` at `corrPower` 1; a bin with `m = 0` is 1 at `p = 0`, as
   NumPy's `0**0`, else 0);
3. `CC = max(Re IFFT2(cc), 0)` (a NaN stays NaN);
4. `BraggMaxima.find` on `CC` (py4DSTEM's `get_maxima_2D`): `sigma_cc` Gaussian smoothing, the 8-neighbour maxima (`>=` toward
   increasing indices, `>` toward decreasing), the edge boundary on the integer maxima, then the filters in py4DSTEM's order:
   absolute intensity, relative intensity (the reference is the maximum of rank `relativeToPeak`), minimum spacing (brightest
   first, a peak is dropped if within the spacing of a kept one), count;
5. subpixel: `.pixel` stops there; `.parabolic` adds the three-point parabola per axis on the smoothed correlation and replaces the
   intensity by its bilinear interpolation at the refined position; `.multicorr` then refines each position on the unsmoothed
   complex `cc` by matrix-DFT upsampling around the half-pixel-rounded position (`CuboParallax`'s `MatrixDFTCorrelation`, the same
   code that pins `upsampled_correlation`), and sorts by the refined intensity.

Equal intensities are ordered by raster position (py4DSTEM's order there is NumPy's unstable sort); the pins contain no ties. `BraggDiskOptions.tieOrder = .numpy` selects NumPy's order instead (larger row, then larger column first), which the strain map's Bragg vector map uses (docs/strain.md).

## What differs in mac4DSTEM, as named options

The primary behaviour is py4DSTEM's. mac4DSTEM's original detector differed in the places below; each is an option of
`BraggDiskOptions`, off by default, pinned to a frozen copy of that original source.

| Option | py4DSTEM (default) | mac4DSTEM |
|---|---|---|
| `relativeReferenceMinimumRadius` | the reference of the relative cut is the brightest maximum anywhere | when above 0, the brightest maximum at least this far from the brightest one (a saturated direct beam does not set the scale) |
| `nonFinitePixels` | `.propagate`: NaN or infinity spreads through the FFT and the pattern yields no peak | `.neighbourMedian`: each such pixel takes the median of its finite 8-neighbours (0 if none), before smoothing |
| `multicorrOrder` | `.refinedIntensity`: sorted again by the refined intensity | `.correlationIntensity`: left in the order of the integer maxima |
| `BraggDiskOptions.detectorAdapted` | (not in py4DSTEM; its literal spacing 60 and edge 20 suit ~512 px) | spacing = rounded probe radius clamped to [4, max(4, round(min(q)/8))], edge = max(2, trunc(min(q)/24)) |
| `BraggDiskOptions.mac4DSTEM` | | the switches above the app turns on (neighbour-median fill, the multicorr order); every threshold is py4DSTEM's, `minimumRelativeIntensity` 0.005 included |

Not replicated, because they are not numerics of the detector or are below its resolution: the Gaussian taps of radius
`max(1, round(4σ))` against scipy's `int(4σ + 0.5)` (they differ only below σ = 0.125), the kernel construction from a measured
probe with a cosine shoulder (kernels are CuboVirtual's), parameter validation and provenance, and the learned-candidate
refinement. The app's Float32 arithmetic is the opt-in `.single` path below (the default stays the float64 definition, the pins
record the Float32 gap); its per-pattern funnel is `BraggFunnel`. `radial_bksb` and `filter_function` are not provided: the caller preprocesses the pattern.

## Single precision (`BraggDiskOptions.precision = .single`)

`BraggPrecision.double` (the default) is everything above, unchanged. `.single` is the same definition in Float32, for speed:
the pattern copy, the non-finite fill, both Gaussian filters (scipy's taps rounded once to Float; `vDSP_conv` along reflect-padded
rows, row-wise `vDSP_vsma` across rows), the 2-D transform (`vDSP_DFT_zop` along the rows, a transpose, the same along the
columns; the spectrum is kept transposed so no transpose is spent on the way back), the correlation product (`vDSP_zvmul`, or the
hybrid power in `powf`), `max(Re, 0)` and the maxima search run in Float. The few accepted peaks are refined in Double: the parabola
from the Float neighbourhood, the matrix-DFT upsampling on the Float complex correlation widened to Double. The reported intensity
is the Float correlation, widened.

- **Sizes.** The transform is the exact N-point DFT at the pattern's own size, on every detector size (CuboCore's
  `FloatFFT2D(anyRows:columns:)`). A length vDSP's DFT takes (f·2ⁿ with f in 1, 3, 5, 15, ...: 64, 128, 192, 240, 256, 320,
  384, 480, 512, ...) runs on it directly, with the same calls and bits as before; any other (56, 100, 127, 130, 165, ...)
  runs as Bluestein's chirp-z through a vDSP DFT of the shortest length M ≥ 2N − 1 vDSP takes, slower but held to the same
  tolerances (`SinglePrecisionTests.nonVDSPSizesAgreeWithDouble`: 22 × 21, 165 × 40, 40 × 56).
  `BraggDetector.supportsSinglePrecision(detectorRows:detectorColumns:)` is true for every positive size.
- **Scratch.** A detector keeps a pool of scratch buffers (six `rows × columns` Float planes); a call checks one out and returns
  it. `BraggDisks.detectAll` therefore allocates one per concurrent worker, not one per pattern, and with `.single` hands each
  Float pattern straight from the tile to the detector (no widening). The Float plan and kernel spectrum are built on the first
  `.single` call of a detector.
- **Float entry.** `BraggDetector.detect(_:options:)` and `detectWithFunnel(_:options:)` also take an `UnsafeBufferPointer<Float>`
  (`rows · columns` values) for a caller that holds Float patterns; with `.double` it is widened first.
- **Not held: phase correlation.** At `correlationPower` 0 every bin has unit weight, including bins at rounding-noise level, whose
  phase in Float32 is noise; on the pins the peak positions move by up to 11 px. `.single` is for `correlationPower` of about 0.5 and
  above (the tests hold 0.5, 0.75 and 1); use `.double` for phase correlation.
- **Faint peaks.** The Float transform's absolute error is about 1e-6 of the correlation maximum, so a peak's accuracy falls with its
  height: below 1e-3 of the brightest peak the gaps grow (the pins with the spacing filter off reach peaks of 4e-5).

Measured against py4DSTEM and `.double` (`Tests/CuboBraggTests/SinglePrecisionTests.swift`, the 64 × 64 pins; all counts and
orders equal; case `correlationPower` 0 excluded):

| Quantity | Measured maximum | Tolerance (per quantity) |
|---|---|---|
| Position, peaks above 1e-3 of the brightest, against py4DSTEM | 1.3e-5 px | 5e-5 px |
| Intensity, same peaks, relative | 1.1e-6 (py4DSTEM), 1.8e-6 (`.double`) | 5e-6 |
| Position, fainter peaks (4e-5 to 1e-3 of the brightest) | 4.4e-4 px | 1e-3 px |
| Intensity, fainter peaks, relative | 2.4e-4 | 5e-4 |
| Real correlation map, fraction of its maximum (`correlationPower` 0.5 to 1, with σ) | 2.1e-6 | 1e-5 |
| Complex product `cc`, fraction of its largest magnitude | 1.2e-5 | 3e-5 |
| Non-square and wide-filter grids (64 × 48, 48 × 64, 16 × 64, 16 × 16 with σ 5, 32 × 80) map / product | 4.0e-7 / 2.5e-7 | as above |
| 256 × 256 benchmark scene, position / relative intensity, poly | 1.0e-5 px / 3.6e-7 | |

The app's own tolerance against py4DSTEM is 2e-4 px; `.single` is inside it by a factor of 15 for peaks of any usable height.

### Timing (256 × 256, Apple M5 Pro, 18 cores)

`CUBOKIT_BENCH=1 swift test -c release --filter BraggBenchmark` (a 9-disk synthetic scene with noise, `BraggDiskOptions.mac4DSTEM`,
edge 10, spacing 12, sigma 2). Wall ms per pattern.

| Path | `.parabolic` serial | `.parabolic` `detectAll`, 18 cores | `.multicorr` serial | `.multicorr` `detectAll`, 18 cores |
|---|---|---|---|---|
| `.double` | 5.31 | 0.87 | 40.2 | 9.7 |
| `.single` | **0.47** | **0.140** | 35.3 | 9.3 |

With `.multicorr` the time is the matrix-DFT refinement in Double (`CuboParallax`, about 4 ms per peak; a Float matrix DFT there is the next speed-up), not the
correlation, which is why the two precisions are close there.

## The threshold measured from the scan (`BraggThreshold`)

`minimumRelativeIntensity` is a share of the brightest disk, 0.005 in py4DSTEM. Where the noise starts on that scale depends on the
exposure. `BraggThreshold.measure(in:kernel:options:probeRadius:settings:isCancelled:progress:)` finds it from the scan and leaves
`BraggDiskOptions` as it is: the caller decides whether to use the value.

**The rule.** A disk is usually there again at the next scan position, a noise maximum is not. A maximum of relative intensity `a` is
unrepeated at the threshold `t` when `a >= t` and neither the position before nor the one after in the scan line has a maximum of
at least `t / 2` within the match radius, which is half the probe radius and at least 1.5 px. The threshold is the lowest one of the
range at and above which at most one pattern in twenty holds an unrepeated maximum. With `b` the brightest partner, `a` is unrepeated
for `2b < t <= a`, so the rule is evaluated exactly. The value is rounded up to three digits: the number shown is the number used.

**What it reads.** 600 patterns are judged (`Settings.patternCount`), on an even grid over the scan; in a smaller scan every position
with two neighbours. With their neighbours that is up to 1800 patterns read. Detection is the caller's (`options`, without the peak
cap), down to half of the lowest threshold considered (`Settings.range`, 0.0003 to 0.03). With a `minimumAbsoluteIntensity`, half of it
is enough for a neighbour. A pattern is judged when it and both neighbours have maxima, among them the
reference of the relative cut.

**What it returns.** `outcome` holds the threshold with the share of patterns that hold an unrepeated maximum and the disks per
pattern, or the reason there is none: `.scanTooSmall` (no position has two neighbours), `.tooFewPatterns` (fewer than 20 judged),
`.aboveRange` (too many unrepeated maxima at the highest threshold considered). `atGivenThreshold` is the same at the options' own
cut, so that the difference in disks per pattern can be shown, and `curve` the same over the range.

**Five published scans** (26 scan lines of each, spread over the scan). Kernel: a synthetic probe of the radius given, width 2 px, with a sigmoid
trench from one to two radii; `edgeBoundary` 2, `correlationSigma` 2. Python is the same rule on a NumPy
transcription of `find_Bragg_disks`, on the same 600 patterns; the kit's value is Python's rounded up. The fifth column repeats it
in Python on four other grids of 600 patterns:

| Scan | Radius, spacing (px) | Kit | Python, same patterns | Python, other patterns | Disks per pattern at 0.005 | at the measured cut |
|---|---|---|---|---|---|---|
| Al-Cu-Li A (Zenodo 6645396) | 2, 3 | 0.00115 | 0.001145 | 0.00108 to 0.00119 | 23.2 | 28.9 |
| Al-Cu-Li B (same) | 2, 3 | 0.00155 | 0.001545 | 0.00150 to 0.00156 | 23.1 | 26.2 |
| steel with G-phase (5597738) | 4, 8 | 0.00144 | 0.001434 | 0.00137 to 0.00146 | 16.7 | 24.4 |
| Al-Mg-Si with β″ (2652906) | 2.5, 4 | 0.0119 | 0.01182 | 0.0118 to 0.0128 | 13.9 | 11.6 |
| Sb₂Se₃ film (24723074) | 6, 10 | 0.0106 | 0.01055 | 0.0101 to 0.0106 | 27.7 | 15.4 |

**Whose rule.** Neither py4DSTEM nor pyxem has one. Setting a detection threshold by the noise maxima it lets
through is standard (Rickgauer, Grigorieff & Denk, eLife 6 (2017) e25648, with a noise model). The neighbours take the model's place
here, because a Poisson model of the single pattern left 0.4, 2.5 and 13.6 noise maxima a pattern on scan A, Al-Mg-Si and steel. One pattern in
twenty, half the threshold for a partner, the match radius and 600 patterns are the kit's choices. What the threshold changes in phase
maps: 4DSTEM-Studio#612.

**Limits.** A noise maximum can have another one near its place in a neighbour by chance and does not count then. The share of
such patterns grows as the match radius nears the peak spacing: on simulated scans with 5 px spacing 5 to 8 % of the patterns
held a noise maximum at radii up to 3 px, 11 to 19 % at 4.5 px. What stands at the same place in every pattern (a hot pixel, a
detector seam) counts as a disk. Where the scan step is larger than the grains, real disks count as unrepeated: the threshold
comes out too high and weak disks are lost, or there is none. Not measured: a scan with a detector descan so strong that a disk
moves by more than the match radius from one position to the next.

## Funnel

`BraggDetector.detectWithFunnel(_:options:)` returns the peaks of `detect` (identical) and a `BraggFunnel`: the number of maxima
after each stage in py4DSTEM's order (local maxima inside the edge boundary, absolute cut, relative cut, spacing, accepted),
whether the peak cap dropped any, the relative cut's reference intensity (nil when the cut is off or no maximum of rank
`relativeToPeak` exists; `relativeReferenceWasAvailable` tells which), the maximum of the smoothed correlation, and the number of
non-finite pixels `.neighbourMedian` replaced. `BraggMaxima.findWithFunnel` is the same on a correlation map the caller supplies
(its `nonFinitePixelCount` is 0). The fields mirror mac4DSTEM's `DiskDetectionPatternDiagnostics`. In `.single`, the maxima
count can differ from `.double`'s by maxima that are rounding noise of the zero-valued parts of the map; counts after the relative cut
agree on the pins.

## Non-finite pixels

`BraggDetector.fillNonFinite(_:rows:columns:)` (a Double or a Float image, in place; returns the count replaced) is the app's
fill: each NaN or infinite pixel becomes the median of its finite 8-neighbours, 0 when it has none, neighbours read before any
replacement. `BraggDiskOptions.nonFinitePixels = .neighbourMedian` applies it before any smoothing; it is public for callers that
fill elsewhere (the origin calibration's Friedel path). A finite image is untouched. An image that does not fill `rows x columns`
throws `CuboBraggError.shapeMismatch` and stays as it was.

## Probe ring hint

`ProbeRingHint.outerEdge(of:)` suggests the radius of a trench kernel when the probe is a bullseye: the outer edge of the
ring structure of the mean pattern. It has no py4DSTEM counterpart and is pinned to mac4DSTEM's original source, with the probe size from py4DSTEM's `get_probe_size` (the kit's `ProbeSize.estimate` is
bit for bit the same) feeding the app's code. The 20 % edge, the 0.25 dip and the guard `outer <= min(q)/8` are the app's, measured
on its datasets: a hint to offer, not a default.

## Pins and tolerances

`tools/bragg/pins.py` runs two oracles and writes `Tests/CuboBraggTests/Fixtures/bragg.{json,f64}` (519 KB; the scenes are synthetic
logistic-edge disks at fractional positions with seeded noise, three scenes: 64 × 64, 40 × 56 which is Bluestein on both axes, and a
variant scene):

- py4DSTEM 0.14.19 (`f050d207`), the public `find_Bragg_disks`: 30 cases covering pixel, poly and multicorr (factors 3, 8, 16), corr
  power 1, 0.5 and 0, `sigma_dp`, `sigma_cc` 0, absolute, relative and ranked-relative cuts, spacing, edge 0, 1, 5 and 30, the peak
  cap, a non-square non-power-of-two detector, and a pattern with NaN and infinity (no peaks). The generator asserts there are no
  tied intensities.
- the frozen copy of mac4DSTEM's original detector, compiled unchanged apart from access qualifiers and shims (`ProbeKernel`'s fields, a probe-size stub fed from
  py4DSTEM), linked with ImagoKit 0.1.1's Float32 `FFT2D`: ten cases including the three options above, which the generator asserts
  change the answer.

Measured gaps (peak counts and order equal in every case): py4DSTEM, position 1.5e-12 px and relative intensity 1.3e-13, tolerance
1e-9 px and 1e-10; original source, position 1.8e-4 px and relative intensity 1.2e-6 (Float32), tolerance 1e-3 px and 1e-5. The Gaussian filter
gained an `Edge` mode (`reflect` is scipy's default and what `find_Bragg_disks` uses; `nearest` stays the default of the origin
measurement), pinned to scipy in `GaussianEdgeTests`.

The disk matrix (`tools/bragg-matrix/pins.py`, `Tests/CuboBraggTests/Fixtures/bragg-matrix.{json,f64}`, 6.7 MB) checks the same
detector on nanobeam patterns like a user's. Patterns: abTEM 1.0.10 (Lobato, 20 nm, 200 kV, a probe at the centre), twelve zones of
fcc Al and Au, diamond Si, MgO, bcc Fe, SrTiO3, hcp Mg, WS2 and rutile TiO2, at 2 and 4 mrad, read onto a 128 × 128 detector of
0.625 mrad per pixel, noiseless and at 2e4 electrons. The run is end to end:
- the vacuum probe's radius (`ProbeSize.estimate` against `get_probe_size`, 1e-12 relative);
- its sigmoid kernel (`ProbeKernel.sigmoid` against `Probe.get_kernel(mode="sigmoid", radii=(r, 2r))`, 1e-12 of its maximum);
- `find_Bragg_disks` with poly and multicorr subpixel (the peaks as sets: 1e-9 px and 1e-10 relative, as above);
- recall: the share of the strong discs (2 % of the strongest diffracted disc) found inside their disc, never below py4DSTEM's.

py4DSTEM's own recall at these keywords (relative cut 0.005 of the direct beam) runs from 0.2 (MgO [001], Au [111]) to 1. A
strongly diffracting crystal keeps only its brightest discs, which is py4DSTEM's answer, not a miss of the port. In a 20 nm
crystal a disc is brightest near its exact Bragg condition, its inner edge, so the correlation maximum can sit about 10 % of g
inside the disc's geometric centre. The 24 noiseless poly cases run on every pull request; the other 72 also run in the fast
target (each is a single 128 × 128 pattern).

Recorded data (`tools/bragg-real/pins.py`, `Tests/CuboBraggTests/Fixtures/bragg-real.{json,f64,u8}`, 3.8 MB) holds the detector
on 14 patterns of two public datasets (CC-BY-4.0, credited in `NOTICE`): a precession scan of a twinned GaAs nanowire (Zenodo
14113591, 144 × 144 uint8 at 300 kV) and NiO and layered oxide grains on a four-chip detector with its gaps (Zenodo 8233585,
384 × 384 uint8), one off-sample pattern each. Neither has a vacuum probe, so the recipe is py4DSTEM's tutorial for that case
(orient_strain_01_WS2): the radius of the scan's mean pattern (`get_probe_size`), a synthetic probe of that radius
(`SyntheticProbe.make`, width 0.7), its sigmoid kernel (radii 1.2 r and 4 r), then `find_Bragg_disks` with the tutorial's
keywords and the two it tunes per dataset: the absolute floor just above the off-sample noise peaks (8 and 1) and the
spacing under the spot spacing (5 and 8 px). Tolerances as above; the off-sample patterns give the direct beam at most.

Regenerate with `tools/bragg/pins.py` (`CONTRIBUTING.md`); the matrix with `tools/bragg-matrix/pins.py` in that environment
plus `tools/bragg-matrix/requirements.txt`; the recorded data with `tools/bragg-real/pins.py` in the py4DSTEM environment
(it downloads the two files from Zenodo once and checks their MD5).
