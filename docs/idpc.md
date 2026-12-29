# Fourier iDPC

`IDPC.integrate` is the Fourier integration of a DPC field (the method mac4DSTEM used before the kit). It is distinct
from py4DSTEM's iterative DPC, also in CuboPhase. The fixture oracle is a NumPy 2.5.0 float64 transcription of that
algorithm, not a call to py4DSTEM. Synthetic phase derivatives supply a separate
planted truth on the periodic, unregularized case.

The input field must already be in the scan frame. Row components integrate along
scan rows; column components along scan columns. The phase spectrum is
−i(qr·Fr+qc·Fc)/(2π(q²+εq²max)); the zero-frequency coefficient is zero.
Each field component is mean-subtracted before padding. The zero-padded solve
centers the field in the enlarged domain using floor offsets, crops to the original
scan, and subtracts the cropped phase mean. Opposite edges are adjacent for a
periodic solve. A mirrored solve (below) extends the field to twice the rows and
columns. Default boundary: padding by 2. Default regularization: 1e-4, and 0 for the mirrored solve. Both choices are
public parameters. Fractional padding is unsupported.

Physical calibration accepts scan sampling in Å per pixel and reciprocal sampling
in Å⁻¹ per detector pixel; the gradient scale is 2π times reciprocal sampling.
No wavelength, voltage, unit-string parser, settings or calibration object is ported.
The result is projected phase in radians up to its fixed zero-mean gauge, at full height only without regularization and
within the limits below.

## Which boundary, and what the regularization costs

With padding by 2 and the regularization 1e-4 (the defaults) the map is not a phase in radians. The regularization adds
5e-5 per squared scan step to q², so a feature wider than about ten scan positions comes out too weak, and the padding
takes the gradient to end at the edge of the scan. A lattice comes out right, on an even background.

`.mirrored` continues the phase beyond every edge as its mirror image (P. Bon, S. Monneret, B. Wattellier, Applied
Optics 51, 5698, 2012, doi 10.1364/AO.51.005698), so the phase needs neither to vanish nor to repeat there, and no
regularization is needed. The solve itself loses no height. What is taken off the shifts before it does.

Share of the true height of planted phases, a plane taken off both the map and the truth (`tools/idpc/planted.py`).
"Mean off" is the call alone; "plane off" is the call after `CenterOfMassReference.planeFit`:

| Object | Scan | Defaults, mean off | `.mirrored`, mean off | `.mirrored`, plane off | py4DSTEM, mean off | py4DSTEM, plane off (its default) |
|---|---|---|---|---|---|---|
| lattice, period 8 | 128 x 128 | 0.98 | 1.00 | 1.00 | 1.11 | 1.11 |
| | 256 x 256 | 0.99 | 1.00 | 1.00 | 1.11 | 1.11 |
| blob, sigma 10 | 128 x 128 | 0.75 | 1.00 | 0.92 | 1.00 | 0.93 |
| | 256 x 256 | 0.72 | 1.00 | 0.98 | 1.00 | 0.98 |
| blob, sigma 25 | 128 x 128 | 0.53 | 1.00 | 0.55 | 1.00 | 0.55 |
| | 256 x 256 | 0.41 | 1.00 | 0.88 | 1.00 | 0.88 |
| blob at the edge, sigma 15 | 128 x 128 | 0.48 | 1.00 | 0.84 | 1.00 | 0.84 |
| | 256 x 256 | 0.40 | 1.00 | 0.91 | 1.00 | 0.91 |
| step | 128 x 128 | 0.67 | 1.00 | 0.98 | 1.00 | 0.98 |
| | 256 x 256 | 0.46 | 1.00 | 0.98 | 1.00 | 0.98 |

py4DSTEM is the iterative `DPC` of version 0.14.19 with up to 64 iterations, no high-pass filter and padding by 2. For
wide objects it gives what `.mirrored` gives after the same step; its central differences overstate a fine lattice.

What to know before reading a height from the map:

- **The mean slope of the phase is gone.** The call takes the mean off each component, because the position of the
  undeflected beam is rarely known that well. So the map has no mean slope: a wedge comes back flat, and a step from one
  side of the scan to the other comes back tilted. Without the plane taken off map and truth, the share of the step in
  the table is 0.49 instead of 1.00.
- **A slope left in the shifts bends the whole map.** Descan does that. A slope of 0.05 rad a step from edge to edge gives
  a bowl of 3.19 rad instead of 0.44 rad with the defaults (256 x 256).
- **Taking the slope off costs height.** `CenterOfMassReference.planeFit` removes a linear descan, and with it the part
  of the phase that is a parabolic dome or a saddle over the whole scan. A blob near the middle whose width at half
  height is a tenth of the scan keeps 98 %, a fifth 91 %, half of the scan 49 %; at the edge it loses more. A curved
  descan is not taken off by a plane. A scan alone can't tell the two apart. An origin measured apart from the specimen,
  on vacuum or on a reference scan, takes the descan off without this loss.
- **Noise.** An empty specimen with 0.01 rad a step of noise in each shift gives a map that scatters by 0.0077 rad with
  the defaults, 0.0095 rad with `.mirrored` and 0.0124 rad with py4DSTEM (256 x 256; it scales with the noise). For
  counting noise alone and a uniform disk of radius k (Å⁻¹), a scan step s (Å) and N electrons a position, the noise is
  π k s / √N.

For a lattice on an even background keep the regularization, and do not label that map as a phase in radians. The same
holds for `.mirrored` with a regularization above 0.

Two public scans, each with the plane taken off and turned to the least curl:

- A magnetic particle, 306 x 326 positions (Zenodo 7350485, without and with precession): the defaults show 30 % of the
  height that py4DSTEM gives, `.mirrored` agrees with py4DSTEM within 0.1 % in height and 0.4 % in shape.
- Strontium titanate at about 280 electrons a position, 500 x 492 positions (Zenodo 5572123): the strongest lattice wave
  is within 5 % of py4DSTEM's in both. py4DSTEM and `.mirrored` also show a wide background, about six times as strong as
  with the defaults; the scan alone does not say how much of it is specimen and how much is descan.

Fixtures (`tools/idpc/pins.py`) cover 7×10 periodic with anisotropic sampling, 8×8 at 2× padding and
regularization 1e-4, and 7×10 at 3× padding with calibrated gradient scale,
anisotropic sampling and regularization 0.03. The odd rectangular padded grid
checks centering, frequency ordering and crop/gauge. All input and output samples
are committed; no private data is included. Double precision throughout, absolute
phase tolerance 1e-12 radians. No bit-exact claim. No microscope validation.

Measured maximum absolute gaps: periodic 7.772e-16 rad, 2× padded 2.221e-16 rad,
3× physically calibrated padded 3.331e-16 rad. Fixture size 16,353 bytes. The tests cover all pins, the periodic
planted phase and the invalid calibration, input and overflow cases. The mirrored solve has no fixture: its tests plant every
cosine that fits the scan and has no mean slope (recovered within 1e-12) and four objects of the table at 128 x 128
(share within 1 %).
