"""Which power of the intensity should a disk weigh with in a strain fit (CuboKit#124)? Simulated patterns with known strain.

Bloch-wave convergent-beam discs of Si and of coherent Si0.82Ge0.18, stretched by 1.2 % along [001], down [110] at 300 kV, for random small tilts
and several thicknesses; py4DSTEM finds the disks, and the lattice is fitted with different weights as `LatticeStrain.fitRobust` does. The truth is 0
in Si, the planted strain across the layers and 0 in their plane. Nothing here is a pin; docs/strain.md has the results.

  python tools/strain/weights.py [cases ...]      # the names in CASES; the two precessed ones take 15 minutes each on four cores, the rest as long together

Model: zone-axis Laue zone, Lobato and Van Dyck's scattering factors (py4DSTEM's table), B = 0.46 A^2, absorption U' = 0.03 U, 30 % of the
electrons in a smooth diffuse background, Poisson noise. The detector is that of py4DSTEM's Si/SiGe scan (128 x 128, {111} at 15 px, turned by 18 deg).
Run with py4DSTEM 0.14.18.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import contextlib, io, sys, warnings
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    import py4DSTEM
    from py4DSTEM.process.utils import single_atom_scatter

VOLT, PLANCK, MASS, CHARGE, LIGHT = 300e3, 6.62607015e-34, 9.1093837e-31, 1.602176634e-19, 299792458.
WAVELENGTH = PLANCK / np.sqrt(2 * MASS * CHARGE * VOLT * (1 + CHARGE * VOLT / (2 * MASS * LIGHT**2))) * 1e10  # A
GAMMA, K = 1 + CHARGE * VOLT / (MASS * LIGHT**2), 1 / WAVELENGTH
A0, PLANTED, GE = 5.4310, 0.012, 0.18
SIZE, CENTRE, PIXEL = 128, np.array([63.9, 63.9]), 0.31891931643691346 / 15.3  # 1/A
TURN = np.deg2rad(-18.)
TURNED = np.array([[np.cos(TURN), -np.sin(TURN)], [np.sin(TURN), np.cos(TURN)]])  # crystal frame to detector frame: v @ TURNED.T
BACKGROUND = 0.3
BASIS = np.array([[np.sqrt(2) / A0, 1 / A0], [np.sqrt(2) / A0, -1 / A0]])  # {111} of Si: x in the layers, y across them
# name: probe radius in px, patterns of each crystal, largest tilt in mrad, thicknesses in A, doses in electrons per pattern, precession in mrad
CASES = {'thick': (3., 40, 5., range(500, 1101, 100), (1e5, 1e4, 3e3), 0), 'small-tilts': (3., 40, 1.5, range(500, 1101, 100), (1e5, 1e4, 3e3), 0),
         'wide-probe': (6., 30, 5., range(500, 1101, 100), (1e5, 1e4, 3e3), 0), 'thin': (3., 40, 5., range(100, 301, 50), (1e5, 1e4, 3e3, 1e3), 0),
         'thick-precessed': (3., 24, 5., range(500, 1101, 200), (1e5, 1e4, 3e3, 1e3), 8.7),
         'thin-precessed': (3., 24, 5., range(100, 301, 100), (1e5, 1e4, 3e3, 1e3), 8.7)}
AZIMUTHS = 24  # directions of the beam on the precession cone
WEIGHTS = [('I^2, no pass (py4DSTEM)', 2, False), ('I', 1, True), ('I^0.5', .5, True), ('I^0.25', .25, True), ('equal', 0, True)]


def scattering_factor(z, q):
    table = single_atom_scatter(elements=[z], composition=[1], q_coords=q.ravel(), units='A')
    table.get_scattering_factor(elements=[z], composition=[1], q_coords=q.ravel(), units='A')
    return table.fe.reshape(q.shape)


class Crystal:
    """Si with a share `ge` of Ge, stretched by `strain` along [001]; its Bloch waves down [110]."""
    def __init__(self, ge, strain, largest=2.2, b=0.46, absorption=0.03):
        hkl = np.array([(h, -h, l) for h in range(-14, 15) for l in range(-14, 15) if h % 2 == l % 2])
        g = np.c_[(hkl[:, 0] - hkl[:, 1]) / np.sqrt(2) / A0, hkl[:, 2] / (A0 * (1 + strain))]
        near = np.hypot(*g.T) < largest
        order = np.argsort(np.hypot(*g[near].T))
        hkl, self.g = hkl[near][order], g[near][order]
        between = self.g[:, None] - self.g[None]
        q = np.hypot(between[..., 0], between[..., 1])
        steps, index = np.unique(q.round(9), return_inverse=True)
        f = ((1 - ge) * scattering_factor(14, steps) + ge * scattering_factor(32, steps))[index.reshape(q.shape)] * np.exp(-b * q * q / 4)
        # Atoms at +-(1/8, 1/8, 1/8), so that the structure factors are real; four lattice points.
        structure = f * 8 * np.cos(2 * np.pi * (hkl[:, None] - hkl[None]).sum(-1) / 8)
        self.potential = GAMMA / (np.pi * A0**3 * (1 + strain)) * structure
        self.absorbing = absorption * self.potential / (2 * K)
        np.fill_diagonal(self.potential, 0)

    def intensities(self, k, thicknesses):
        """|psi_g|^2 for the incident directions k (their part in the plane, 1/A): directions x thicknesses x beams."""
        out = np.empty((len(k), len(thicknesses), len(self.g)), np.float32)
        beams = np.arange(len(self.g))
        for start in range(0, len(k), 64):
            part = k[start:start + 64]
            matrix = np.repeat(self.potential[None] / (2 * K), len(part), 0)
            matrix[:, beams, beams] = -(2 * part @ self.g.T + (self.g**2).sum(-1)) / (2 * K)
            values, vectors = np.linalg.eigh(matrix)
            damping = np.einsum('nij,ik,nkj->nj', vectors, self.absorbing, vectors, optimize=True)
            for t, thickness in enumerate(thicknesses):
                phases = np.exp(2j * np.pi * values * thickness - 2 * np.pi * damping * thickness) * vectors[:, 0]
                out[start:start + 64, t] = np.abs(np.einsum('ngj,nj->ng', vectors, phases))**2
        return out


def disc(radius, step=.25):
    a = np.arange(-int(radius / step) - 1, int(radius / step) + 2) * step
    points = np.stack(np.meshgrid(a, a, indexing='ij'), -1).reshape(-1, 2)
    return points[np.hypot(*points.T) <= radius]


def deposit(places, weights, image):
    corner = np.floor(places).astype(int)
    part = places - corner
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = corner[..., 0] + dx, corner[..., 1] + dy
        inside = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
        np.add.at(image, (x[inside], y[inside]), (weights * abs(1 - dx - part[..., 0]) * abs(1 - dy - part[..., 1]))[inside])


def patterns(job):
    """One tilt at every thickness, averaged over the precession cone if there is one."""
    radius, thicknesses, precession, ge, strain, tilt, seed = job
    step = .5 if precession else .25
    crystal, points = Crystal(ge, strain), disc(radius, step) + np.random.default_rng(seed).uniform(-step / 2, step / 2, 2)
    azimuth = 2 * np.pi * (np.arange(AZIMUTHS) + .5 * (seed % 2)) / AZIMUTHS
    cone = precession * 1e-3 / WAVELENGTH * np.c_[np.cos(azimuth), np.sin(azimuth)] if precession else np.zeros((1, 2))
    waves = np.mean([crystal.intensities(tilt + beam + points * PIXEL @ TURNED, thicknesses) for beam in cone], 0)
    centres = CENTRE + crystal.g @ TURNED.T / PIXEL
    images = np.zeros((len(thicknesses), SIZE, SIZE))
    for g in np.flatnonzero(((centres > -radius - 2) & (centres < SIZE + radius + 2)).all(1)):
        for t in range(len(thicknesses)):
            deposit(centres[g] + points, waves[:, t, g].astype(float), images[t])
    return (images / len(points)).astype(np.float32)


def solve(design, places, weights):
    root = np.sqrt(weights)[:, None]
    return np.linalg.lstsq(design * root, places * root, rcond=None)[0]


def fitted(design, places, intensity, power, second_pass):
    """`LatticeStrain.fitRobust`, or without its second pass; power 2 without it is py4DSTEM's `fit_lattice_vectors`."""
    weights = np.maximum((intensity / intensity.max())**power, 1e-6)
    lattice = solve(design, places, weights)
    distance = np.hypot(*(places - design @ lattice).T)
    middle = np.median(distance)
    keep = distance <= max(.35, middle + 3 * max(1.4826 * np.median(abs(distance - middle)), .05))
    return solve(design[keep], places[keep], weights[keep]) if second_pass and keep.sum() >= 5 else lattice


def lattices(job):
    """The two vectors that each weight gives for one noisy pattern, in the crystal's frame (1/A)."""
    image, radius, kernel, stretched, dose, seed = job
    x, y = np.meshgrid(*2 * [np.arange(SIZE) - CENTRE[0]], indexing='ij')
    diffuse = 1 / (1 + (x**2 + y**2) / 20**2)**1.5
    image = (1 - BACKGROUND) * image.astype(float) + BACKGROUND * image.astype(float).sum() * diffuse / diffuse.sum()
    image = np.random.default_rng([*seed, int(np.log10(dose) * 10)]).poisson(image * dose).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        disks = py4DSTEM.DataCube(image[None, None]).find_Bragg_disks(
            template=kernel, corrPower=1, sigma_dp=0, sigma_cc=0, edgeBoundary=4, minRelativeIntensity=.005, minAbsoluteIntensity=0,
            minPeakSpacing=max(4, 1.33 * radius), subpixel='multicorr', upsample_factor=16, maxNumPeaks=70).raw[0, 0].data
    places, intensity = np.c_[disks['qx'], disks['qy']], disks['intensity']
    nodes = np.array([(1, h, k) for h in range(-6, 7) for k in range(-6, 7)], float)
    expected = nodes @ np.vstack([CENTRE, BASIS @ TURNED.T / PIXEL / (1 + PLANTED / 2 if stretched else 1)])
    nearest = ((places[:, None] - expected[None])**2).sum(-1).argmin(1)
    indexed = np.hypot(*(places - expected[nearest]).T) < 2.7
    if indexed.sum() < 6:
        return np.full((len(WEIGHTS), 2, 2), np.nan)
    return np.array([fitted(nodes[nearest][indexed], places[indexed], intensity[indexed], power, second)[1:] * PIXEL @ TURNED
                     for _, power, second in WEIGHTS])


def main(names):
    with Pool(4) as pool:
        for name in names:
            radius, count, tilt, thicknesses, doses, precession = CASES[name]
            thicknesses = np.array(thicknesses, float)
            random = np.random.default_rng(7)
            size, angle = tilt * 1e-3 * np.sqrt(random.random(count)), 2 * np.pi * random.random(count)
            tilts = np.c_[size * np.cos(angle), size * np.sin(angle)] / WAVELENGTH
            jobs = [(radius, thicknesses, precession, ge, strain, t, n) for ge, strain in ((0., 0.), (GE, PLANTED)) for n, t in enumerate(tilts)]
            images = np.array(pool.map(patterns, jobs, chunksize=1)).reshape(2, count, len(thicknesses), SIZE, SIZE)
            image = np.zeros((SIZE, SIZE))
            deposit(CENTRE + disc(radius), np.ones(len(disc(radius))), image)
            probe = py4DSTEM.Probe((image / len(disc(radius))).astype(np.float32))
            with contextlib.redirect_stdout(io.StringIO()):
                measured, x, y = probe.measure_disk()
                kernel = np.asarray(probe.get_kernel(mode='sigmoid', origin=(x, y), radii=(0, 4 * measured)))
            print(f'\n{name}: probe radius {radius:g} px, {thicknesses[0] / 10:g} to {thicknesses[-1] / 10:g} nm, tilts to {tilt:g} mrad, precession {precession:g} mrad')
            print('RMS error of the strain across the layers in Si / SiGe, then in their plane, in %')
            for dose in doses:
                jobs = [(images[m, n, t], radius, kernel, m == 1, dose, (m, n, t)) for m in (0, 1) for n in range(count) for t in range(len(thicknesses))]
                found = np.array(pool.map(lattices, jobs, chunksize=8)).reshape(2, -1, len(WEIGHTS), 2, 2)
                strain = np.eye(2) - np.einsum('ij,...jk->...ik', np.linalg.inv(BASIS), found)
                strain = 100 * (strain - np.nanmedian(strain[0], 0))  # against the median of Si, as in a map
                truth = 100 * (1 - 1 / (1 + PLANTED))
                for w, (label, _, _) in enumerate(WEIGHTS):
                    rms = [np.sqrt(np.nanmean(v**2)) for v in (
                        strain[0, :, w, 1, 1], strain[1, :, w, 1, 1] - truth, strain[0, :, w, 0, 0], strain[1, :, w, 0, 0])]
                    print(f'  {dose:6g} e  {label:24s} {rms[0]:5.2f} / {rms[1]:4.2f}   {rms[2]:5.2f} / {rms[3]:4.2f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or list(CASES))
