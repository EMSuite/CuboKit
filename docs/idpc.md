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
columns. Default boundary: padding by 2. Default regularization: 1e-4, and 0 for the mirrored solve. Both choices are public parameters. Fractional padding is unsupported.

Physical calibration accepts scan sampling in Å per pixel and reciprocal sampling
in Å⁻¹ per detector pixel; the gradient scale is 2π times reciprocal sampling.
No wavelength, voltage, unit-string parser, settings or calibration object is ported.
The result is projected phase in radians up to its fixed zero-mean gauge, at full height only without regularization.

## Which boundary, and what the regularization costs

With padding by 2 and the regularization 1e-4 (the defaults) the map is not a phase in radians. The regularization adds
5e-5 per squared scan step to q², so a feature wider than about ten scan positions comes out too weak, and the padding
takes the gradient to end at the edge of the scan. A lattice comes out right, on an even background.

`.mirrored` continues the phase beyond every edge as its mirror image (P. Bon, S. Monneret, B. Wattellier, Applied
Optics 51, 5698, 2012, doi 10.1364/AO.51.005698), so the phase needs neither to vanish nor to repeat there, and no
regularization is needed. Share of the true height of planted phases, a plane taken off both, from
`tools/idpc/planted.py`:

| Object | Defaults, 128 x 128 | Defaults, 256 x 256 | `.mirrored`, both | py4DSTEM `DPC`, 128 x 128 | py4DSTEM `DPC`, 256 x 256 |
|---|---|---|---|---|---|
| lattice, period 8 | 0.98 | 0.99 | 1.00 | 1.11 | 1.11 |
| blob, sigma 10 | 0.75 | 0.72 | 1.00 | 0.93 | 0.98 |
| blob, sigma 25 | 0.53 | 0.41 | 1.00 | 0.55 | 0.88 |
| blob at the edge, sigma 15 | 0.48 | 0.40 | 1.00 | 0.84 | 0.91 |
| step | 0.67 | 0.46 | 1.00 | 0.98 | 0.98 |

py4DSTEM is version 0.14.19 with its defaults: up to 64 iterations, no high-pass filter, padding by 2. Its central
differences overstate a fine lattice, and it stops before the widest features have grown to their height.

What full height costs:

- **Noise.** An empty specimen with 0.01 rad a step of noise in each shift gives a map that scatters by 0.0077 rad with
  the defaults, 0.0095 rad with `.mirrored` and 0.0122 rad with py4DSTEM (256 x 256; it scales with the noise). For
  counting noise alone and a uniform disk of radius k (Å⁻¹), a scan step s (Å) and N electrons a position, the noise is
  π k s / √N.
- **A slope left in the shifts.** Descan or an origin that is a little off bends the whole map. A slope of 0.05 rad a
  step from edge to edge gives a bowl of 3.19 rad instead of 0.44 rad (256 x 256). Take it off first with
  `CenterOfMassReference.planeFit`, as py4DSTEM does by default, or subtract a measured origin. The plane fit also takes
  off a real phase with the same slope, such as a specimen that thickens evenly towards its middle. A constant is
  always taken off by the call. What a plane does not describe stays in the map.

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
cosine that fits the scan (recovered within 1e-12) and the objects of the table.
