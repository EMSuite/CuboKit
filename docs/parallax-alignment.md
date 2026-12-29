# Parallax cross-correlation alignment

`CuboParallax` is a separate product depending only on `CuboCore`'s Double FFT, so the parallax API is importable on
its own (`CuboPhase` holds DPC). It ports the correlation, matrix-DFT refinement, periodic Fourier shifts and
fixed/running-reference stack alignment numerics; the detector grouping, coarse-to-fine schedule, shift-basis
regularisation and masks of `Parallax.reconstruct` are `ParallaxReconstruction` (last section). Everything is Double
on CuboCore's Accelerate/Bluestein FFT for arbitrary dimensions; there are no app, UI or Metal types. The numerical
oracle is py4DSTEM `f050d207` (0.14.19): `align_images_fourier`, `upsampled_correlation`, `dftUpsample`,
`get_shifted_ar` and the running-reference formula in `Parallax.reconstruct`.

The spectrum is `FFT(reference) * conj(FFT(moving))`, without phase-only magnitude normalisation.
An integer maximum is polished parabolically, rounded to a half pixel with ties to even, then refined
on a `ceil(1.5 * factor)` matrix-DFT patch with a final parabolic polish. Frequencies match NumPy's
`fftfreq`, including the positive middle frequency on odd axes. The returned translation is applied to
the moving image and wrapped into `[-size/2, size/2)`. Both polish offsets are zero if the patch maximum
lies on an edge, matching Python's single try/except. Nonfinite offsets on flat peaks use zero; constant images are refused because they cannot identify a translation.

The default upsampling factor is 8; supported factors are 3...64 to bound the quadratic patch allocation.
Images must be finite, at least three pixels on each axis, with checked dimensions and lengths.
Nonfinite intermediate/output values throw. Inputs large enough to exhaust available RAM are not covered
by a streaming or memory-budget API.

The running-reference option deliberately uses complex shifted spectra: its first update replaces the
supplied reference, and later updates average shifted spectra. It does not Fourier-transform the returned
real image to reconstruct that reference, since doing so would lose imaginary Nyquist components.
Fractional shifting uses the real part of the inverse FFT, as Python does; repeated fractional shifts
of even-sized real images can therefore lose their Nyquist component.

## Pinned tests

`tools/parallax/pins.py` checks the reference checkout commit and byte-compares the installed oracle source
files to it. Versions are enforced and recorded in `Tests/CuboParallaxTests/Fixtures/alignment.json`:
Python 3.12.4, NumPy 2.5.0, SciPy 1.18.0, py4DSTEM 0.14.19 (`CONTRIBUTING.md` says how to run a generator).

Four small three-frame stacks cover integer/wrapped shifts (8 × 10), fractional shifts on odd axes
(9 × 11), noisy fractional shifts with a running reference (10 × 12), and a public DM4 diffraction crop
(12 × 14). The latter is `small_datacube.dm4[0,0,250:262,249:263]`; its source SHA-256 is in the fixture.
Only that public test-data crop is committed; no private data is used. Seed: 20261016.
Additional shift pins cover factors 3, 7, 16 and 64 for the first frame of each stack.

Shifts, shifted pixels, aligned means and matrix-DFT patches are compared against direct Python outputs
with normwise relative tolerance `1e-10`, using `max(1, max(abs(expected)))` as the scale.
No bit-for-bit claim is made across FFT/BLAS implementations. Separate planted checks verify the sign and
wrapping: integer inverse shifts within that same tolerance; smooth fractional inverse shifts within
`5e-4` using the same scale (the factor-8 estimator has finite interpolation accuracy).

## The reconstruct call (`ParallaxReconstruction`)

`ParallaxReconstruction.reconstruct(_:options:continuing:memoryLimit:isCancelled:progress:)` ports py4DSTEM `Parallax.reconstruct` (`process/phase/parallax.py`,
pin `f050d207`); `ParallaxReconstruction.process(_:shape:reciprocalSampling:scanSampling:energyEV:options:memoryLimit:isCancelled:progress:)` chains
`ParallaxPreprocessing.prepare`, `reconstruct` and, if asked, `ParallaxSubpixel.kernelDensity` or
`correctPositions` (with the same arguments the single steps take) and returns every product
(`ParallaxProcessingResult`: the preprocessing, the reconstruction, the wavelength, the upsampling limits, the upsampled
image and the position correction). Aberration fitting and correction and depth sectioning stay separate calls that take
`result.reconstruction.alignedStack`, `shifts` and `result.preprocessing.probeAngles`.

`ParallaxPreprocessingResult` now also carries `scanRows`, `scanColumns` and `paddedWindow` (py4DSTEM `_window_pad`,
the window in the padded frame). `correctPositions(window:)` expects `paddedWindow`, not the unpadded `window` (its
comment said so wrongly before).

Schedule and update per bin, as in the source:

- `binSchedule(detectorIndices:options:)`: the bright-field diameter in detector pixels is
  `max(rowRange, columnRange) + 1`; `maxAlignmentBin` is clipped to it; bins are `2^arange(ceil(log(min)/log 2),
  ceil(log(max)/log 2))` from the coarsest down, the last repeated `numIterAtMinBin - 1` times; `alignmentBinValues`
  replaces the schedule (clipped to `1...max`). Defaults are py4DSTEM's (`min 1`, `numIterAtMinBin 2`,
  `centeredAlignmentBins false`, `crossCorrelationUpsampleFactor 8`, `regularizerMatrixSize (1, 1)`,
  `regularizeShifts false`, `runningAverage true`).
- Detector pixels are grouped by `round((index - median(index)) / bin + 0.5)` (`+ 0` when centred; ties to even),
  the groups are visited by radius squared from the centre, ties in lexicographic order; the mean image of a group is
  correlated against the reference (`ParallaxAlignment` spectrum, matrix-DFT refinement and wrap, unchanged). With
  `runningAverage` the reference becomes the average of the shifted group spectra (the first replaces it), exactly as
  `ParallaxAlignment.align`.
- The updated shifts (`shifts + update`) are projected on the shift basis, by least squares: the reciprocal vectors
  (default, no offset term), or with `regularizeShifts` the Bernstein tensor basis of degrees `regularizerMatrixSize`
  on `u = k * 0.5 / max|k| + 0.5`. The fit is the orthogonal projection onto the basis' column space (what
  `numpy.linalg.lstsq(rcond=None)` returns as `basis @ coefs`); columns below `rows * Float.ulpOfOne` of the largest
  column norm are dropped as rank-deficient.
- The stack and the masks are Fourier-shifted by the fitted update, the accumulated shifts are centred by subtracting
  their rounded median (ties to even) and rolling stack and masks by it, and the reconstruction
  `(mean * (1 - clip(m)) + mean(stack * mask)) / (m + 1 - clip(m))`, `m = mean(mask)`, and the error
  `sum(|stack - image| * mask) / (sum(window) * count) / stack mean` are updated. `stack mean` is that of the
  preprocessed stack and does not change.
- Results: `alignedStack`, `stackMask`, `shifts` (row, column; py4DSTEM `_xy_shifts`, the shifts `subpixel_alignment`
  applies to the retained `unshiftedStack`), `image`, `mask`, `errors` (one per bin) and `binValues`.

Named option (from mac4DSTEM's original driver): `emptySchedule = .singlePassAtMinimumBin`. When the bright-field
disk is one pixel wide, no binning is possible; py4DSTEM raises `IndexError` from `bin_vals[-1]` (here
`ParallaxError.invalidInput`, the default) when `numIterAtMinBin > 1`, and otherwise runs no pass; the application
runs one pass at the minimum bin. Its coarse-to-fine bin rules are otherwise py4DSTEM's.

### One bin per call, continuing, Float32

- `reconstruct(continuing:)` is py4DSTEM's `reset=False`: the schedule of `options` runs again from the aligned stack, masks,
  accumulated shifts and image of the earlier result, and the errors and bins are added to its own. The mean of the
  preprocessed stack still scales the error, as `_stack_mean` does. Nil is `reset=True`.
- `reconstructNextBin(previous:)` runs the next bin of one schedule and returns nil after the last. An app can show the
  image between two calls. `previous` must have run the first bins of the same schedule (`invalidInput` otherwise). The
  last result has the bits of `reconstruct` (`binByBinGivesTheSameBits`, all pinned cases, both precisions). `progress`
  counts the groups of the bin, then its images.
- Both take a `ParallaxStreamedPreprocessingResult` too, whose stack was prepared in Float32 from a cube on disk. The
  aligned stack, the masks and the image then stay in Float32, half the memory, as in py4DSTEM; the images are shifted by
  `ParallaxFourierShifter.shiftedSingle`, while correlations, shifts and sums stay Double.
- `memoryLimit` counts the two stacks a call makes beside `input` and `previous`.
- `flatCorrelation`: a group whose mean image is constant has no shift of its own. The kit refuses it (`.refused`, the default);
  `.zeroShift` gives that group a zero update in the fit of the shifts, as the application does; the fit may still move it with the
  others. py4DSTEM's `align_images_fourier` returns NaN for it at most image sizes and a shift of rounding noise at the others. Constant means a root mean square variation of at most 1e-12
  of the mean in Double and 1e-5 in Float32, above the rounding the Fourier shifts leave (contrast that counting noise would
  hide below 1e10 counts per pixel). Before, only a correlation with exactly equal values was refused; at
  lengths vDSP's DFT does not take (49, 100, 131, 165; seen on Linux) a constant image left rounding noise, and its peak was taken as a
  shift of many pixels.
- The images are shifted on several cores at once, on every core as long as the finished images that wait take 256 MB or less (Double
  images of about 1450 x 1450 on eight cores). The sums run in one order, so the bits do not depend on the number of cores, and
  they are those of the version that shifted one image after the other.

### Pins and measured gaps

`tools/parallax/reconstruct_pins.py` runs the real `Parallax(...).preprocess().reconstruct()` (and, for the end-to-end
cases, `subpixel_alignment`) on small synthetic cubes and writes `Tests/CuboParallaxTests/Fixtures/reconstruct.json`
(about 220 KB, versions recorded). Each cube is one smooth random object seen by every bright-field pixel at a shift
linear in the pixel offset, so correlation maxima are unique and float32 cannot flip a tie. Run it from the clone root
as the other pin scripts. The pinned py4DSTEM `reconstruct` ends each bin with `float(<one-element array>)`, which NumPy
2.5.0 (the pinned venv) refuses; the script makes `np.atleast_1d` return its 0-d input for the duration of the call,
which changes no arithmetic. Bright-field disks are small (16 detector pixels, 2.4 px or 2.2 px radius): NumPy's
`argsort` is a stable insertion sort only up to 16 elements (on x86 with AVX2 not even there; `continue_pins.py` says what to set), and the script asserts for every bin that the default
`argsort` of the group radii equals a stable sort. With more than 16 groups per bin and equal radii the order, and so
the running reference, can differ from the kit's (lexicographic); with `runningAverage: false` the order never matters.

| Case | Options | Bins | Shifts (px) | Image | Mask | Errors | Stack |
|---|---|---|---|---|---|---|---|
| default | py4DSTEM defaults | 2, 1, 1 | 1.1e-7 | 2.7e-7 | 1.3e-7 | 2.0e-8 | 5.4e-7 |
| regularized-2x1 | Bernstein (2, 1) | 2, 1, 1 | 1.9e-7 | 2.4e-7 | 2.2e-7 | 1.8e-8 | stack norms 2.7e-7 |
| no-running-centered | running average off, centred bins | 2, 1, 1 | 1.1e-7 | 3.6e-7 | 1.9e-7 | 3.4e-8 | 4.4e-7 |
| explicit-bins-nonsquare | 6 x 9 scan, 8 x 9 detector, bins 3, 2, 1, factor 16, Bernstein (1, 1) | 3, 2, 1 | 9.0e-7 | 5.3e-7 | 6.2e-7 | 4.8e-8 | stack norms 3.3e-7 |
| capped-single-pass | `maxAlignmentBin 2`, `numIterAtMinBin 1`, factor 4 | 1 | 1.7e-7 | 2.3e-7 | 1.4e-7 | 5.8e-9 | stack norms 8.0e-8 |

Gaps are the largest absolute difference over `max(1, max|expected|)`; the bin schedule, the detector pixels and
the number of errors are exact. Written tolerances: shifts 5e-6 px, image, mask, stack and stack norms and mask sum
2e-6, errors 5e-7. The reference works in float32 (eps 1.2e-7) through the shifts, so these are float32 gaps; none is
widened. End to end (`process`, two cases at 0.2 inverse angstrom per pixel, default factor heuristic with limits 1.06 and
2.0 and factor 1.59, and factor 2 with sigma 0.3 and two checkerboard position-correction iterations): shifts 1.1e-7,
upsampled image 2.0e-7 and 1.8e-7, probe offsets 4e-8; written 5e-6 for each, and the limits within 1e-6.

Planted truth (`plantedIntegerShiftsAreRecovered`): nine images that are integer circular shifts of one 11 x 13
random image (content moved by `(a, 2b)` for detector offset `(a, b)`) are aligned to the planted inverse shifts within
1e-6 px and onto the original image within 1e-6, error below 1e-10. It needs 30 passes at the finest bin, because
each pass reduces the offset by about 0.37 (a damped iteration, as in the source), and odd extents, because even extents
lose their Nyquist component in the first fractional shift (the effect noted above), which the pinned cases show too.
`endToEndEqualsChainedSteps` checks that `process` equals the chained single steps exactly (stack, shifts, image,
errors, limits, upsampled image and probe offsets, with and without position correction and without the subpixel stage).

`tools/parallax/continue_pins.py` runs two py4DSTEM calls on the first case, the second (bins 2 and 1, centred, Bernstein (2, 1))
going on from the first (one pass at bin 1), and writes `continue.json`; it also asserts that `reset=True` equals a fresh start.
Its second case has 13 images of 49 x 49 padded pixels, enough to be split over the cores, made from integers so that the Swift test repeats them
exactly. The image is rolled by (3, -2) pixels between the calls, and the second call centres the shifts by a roll of (-3, 2). The Float32 calls are
held to the same cases and the same tolerances as the Double ones, but for the pixels of the second case, 1e-5: at lengths vDSP's DFT does not take,
49 here, the rounding of `shiftedSingle` adds up, by 2e-7 to 5e-7 of the image with every bin (measured at 49 to 165 pixels; it depends on the image
too). At 48, 64 and 128 it hardly grows. Largest gaps on Linux:

| Call | Shifts (px) | Image | Mask | Errors |
|---|---|---|---|---|
| Double, continued | 2.7e-7 | 2.1e-7 | 2.5e-7 | 2.8e-8 |
| Float32, continued | 4.2e-7 | 4.4e-7 | 9.5e-7 | 9.6e-8 |
| Float32, the five cases | 1.3e-6 | 8.5e-7 | 7.8e-7 | 1.4e-7 |
| Double, rolled | 1.3e-7 | 5.8e-7 | 7.2e-7 | 3.6e-8 |
| Float32, rolled | 2.5e-7 | 2.4e-6 | 1.3e-6 | 4.0e-8 |

### Additions of 0.6.0

Six additions, each with defaults that keep the 0.5.0 behaviour. `DefaultUnchangedTests` holds the 0.5.0 outputs
(fixture `legacy050.json`) for `shifted`, `align`, `correct`, `section`, `correctPositions` and `process` on deterministic inputs and
compares the new code within 1e-12 of `max(1, max|expected|)`; the measured gap is zero.

- **`ParallaxFourierShifter`** (`Sendable`, immutable): the FFT plan is built once. `shifted(_:by:)`, a batch
  `shifted(_:by:isCancelled:progress:)`, `spectrum(of:)`, `inverse(_:)`, `shifting(_:by:)` (the phase ramp on a
  spectrum) and `correlationShift`. It runs the same code as `ParallaxAlignment.shifted`: results are bit-identical
  (tested with exact equality on four shapes, odd and non-power-of-two, and from 16 concurrent threads).
  `shiftedSingle` (Float32) takes every size: lengths vDSP's DFT takes run on it as before (same bits), any other runs
  Bluestein's chirp-z through the Float vDSP DFT of the shortest length M >= 2N - 1 that vDSP takes (384 for 165), chirp
  and kernel computed in Double and rounded once. Against the Double shifter: measured 4.5e-7 of the image range on
  the padded sizes, tested at 1e-5. 49 shifts at 165 x 165 on an M5 Pro, one job, release: 27 ms against 72 ms Double
  (`ShifterBench`, `CUBOKIT_SHIFT_BENCH=1`).
- **`ParallaxAlignment.correlationShift(reference:moving:upsampleFactor:)`** takes two `ParallaxSpectrum` values: the
  estimate of the application's `ParallaxAlignment.correlationShift`, for instance against a running-average
  reference spectrum of shifted spectra. Cross-power `reference * conj(moving)`, no phase normalisation; factors 3...64
  as `shift` (parabolic, then matrix-DFT refinement), factors 1 and 2 the integer maximum alone (the application's
  `upsampleFactor > 2` branch); wrapped into `[-size/2, size/2)`. Pinned to a Float64 NumPy transcription of the
  application source (`tools/parallax/app_pins.py`: three sizes, odd and even, five factors, a three-spectrum
  running-average reference, two planted shifts): measured worst gap 3.3e-14 px, written 1e-11 px. It also equals
  `shift` on the images exactly, and reproduces the py4DSTEM-pinned shifts of `alignment.json` (factor 8) within 1e-10.
- **`ParallaxCorrectionResult.transferReal` / `transferImaginary`**: the transfer function the correction multiplied
  into the image spectrum (`sign(sin chiEven) * exp(-i chiOdd) * envelope`, DC zero). Pinned to the NumPy transcription
  of the application's correction on the three fitted-coefficient cases of `aberrations.json` (lowpass 0.3, highpass 0.12
  applied): measured 2.6e-15, written 1e-12 (the sign of `sin chiEven` is the one discontinuity; the pins' smallest
  `|sin|` on active pixels is 0.004). Multiplying the spectrum by the returned transfer reproduces `image` to 1e-13.
- **Cancellation and progress.** `align`, `ParallaxFourierShifter.shifted` (batch), `ParallaxReconstruction.reconstruct`
  and `process`, `ParallaxDepthSectioning.section` and `ParallaxSubpixel.correctPositions` take `isCancelled: (() ->
  Bool)? = nil` and `progress: ((completed, total) -> Void)? = nil`. Cancellation throws `CancellationError`; it is polled
  before every image, group, batch of images, plane, deposition or iteration (the longest unpolled stretch is one
  correlation, one batch of Fourier shifts, one KDE or one scoring pass). Progress units: one per image (`align`, batch
  shift), per alignment bin (`reconstruct`), per plane (`section`), per iteration (`correctPositions`); `process` reports
  bins followed by position-correction iterations over one total. Results with the closures set and never tripping are
  identical to those without.
- **`ParallaxDepthSectioner`**: the sign-CTF filter, envelope and the forward FFT of every image are computed once in
  the initialiser; `plane(atDepth:)` forms one plane (phase ramp and inverse transform per image only) and may be
  called from several threads. `section` is now a loop over it, so it returns the same planes (bit-identical, tested),
  and an app that wants between-plane cancellation or per-plane results no longer repeats the forward FFTs.
- **Every core after the alignment too.** The upsampled image (`kernelDensity`), the scores of the position correction and
  the depth sections run on every core. Each cell or pixel is added up by one core in the order of the plain loop, so the
  bits are those of the loops they replace, whatever the number of cores (`SubpixelCoresTests` holds the image, the scores
  and the depth sections to plain loops, and the position correction to its result on one core). The depth sections
  compute two images for every core at a time, fewer where that would take more than 256 MB (up to 48 bytes a pixel and
  image; then all of eight cores up to about 800 x 800 pixels, one core from about 1700 x 1700). On 120 images of 150 x
  170 (`SubpixelBench`, the fastest of three runs on four shared Linux cores): the image at factor 2 from 60 to 26 ms,
  with Lanczos 3 from 3.2 to 0.3 s (its weights are also computed once per axis instead of once per cell), two iterations
  of the position correction from 0.9 to 0.4 s in both variants, three depth planes from 0.8 to 0.3 s. Not timed on a Mac
  yet.
- **`ParallaxPositionCorrectionVariant.application`** (option `variant`; `.py4DSTEM` is the default): the application's
  loop. Float offsets, steps and scores (the deposition stays Double and is rounded to Float for scoring, the shifts are
  Float), no regularisation (`gaussianSigma`, `lowpass`, `highpass` must be `nil` or the call is `invalidInput`), the
  step floor `max(step * factor, minimumStep)` applied to rejected sites only, and a zero or non-finite gradient norm
  giving a zero move. Differences from `.py4DSTEM` are visible when the minimum step exceeds the initial step (the
  default loop floors every site) and on flat scores. Pinned to a float32 NumPy transcription (`app_pins.py`, 7 x 6
  scan, 5 images, 3 iterations; plain, checkerboard, and both with the floor above the initial step; plus a flat stack
  for the guard): offsets and scores agree exactly, the image differs by 5.5e-8 relative (the transcription rounds
  it to float32); written tolerances offsets 1e-6 px, scores 1e-6 relative, image 1.2e-7. The `.py4DSTEM` loop on a flat
  stack now throws `nonfiniteValues` where it used to trap on NaN trial coordinates.

### Not provided

Initial aberration shifts (`Parallax.preprocess` with polar parameters) and the normalisation orders above 0 and the
real-space mask of `preprocess` (only the constant-order path of `ParallaxPreprocessing`); `aligned_bf_image_guess`; batching
(`max_batch_size`), GPU and plotting; `virtual_detector_mask`, `integer_pixel_rolling_alignment` and the Fourier
upsampling of `subpixel_alignment`; and cross-correlation upsampling factors outside 3...64. The `lstsq` cut for a
rank-deficient basis is a Gram-Schmidt cut at `count * Float.ulpOfOne` of the largest column norm, not NumPy's SVD
`rcond`; the fitted shifts agree for every full-rank basis (all pinned cases).
