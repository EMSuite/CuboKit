"""How much of a planted phase the Fourier iDPC maps and py4DSTEM's iterative DPC recover, and what noise costs them.

Prints the numbers of docs/idpc.md; writes nothing. Run with the environment of tools/requirements.txt (CONTRIBUTING.md):

    python -I -B tools/idpc/planted.py [scan size, default 256]

The phases have exact derivatives, one scan step apart. Each share is a least-squares fit to the truth with a plane taken
off both. "Plane off" takes the fitted plane off the shifts first (`CenterOfMassReference.planeFit`), which py4DSTEM's
`DPC` does by default; its other column takes only the mean off (`fit_function="constant"`). py4DSTEM's gradient has no
2 pi, so its phase is multiplied by it.
"""
import contextlib
import io
import sys

import numpy as np


def fourier(row, column, regularization, mirrored):
    """`IDPC.integrate` at unit sampling: padded by 2, or mirrored."""
    R, C = row.shape
    a, b = row - row.mean(), column - column.mean()
    if mirrored:
        a = np.block([[a, a[:, ::-1]], [-a[::-1], -a[::-1, ::-1]]])
        b = np.block([[b, -b[:, ::-1]], [b[::-1], -b[::-1, ::-1]]])
        r, c = 0, 0
    else:
        r, c = (2 * R - R) // 2, (2 * C - C) // 2
        a, b = (np.pad(f, ((r, R - r), (c, C - c))) for f in (a, b))
    qr, qc = np.fft.fftfreq(2 * R)[:, None], np.fft.fftfreq(2 * C)[None]
    d = 2 * np.pi * (qr**2 + qc**2 + regularization * 0.5)
    d[0, 0] = np.inf
    p = np.fft.ifft2(-1j * (qr * np.fft.fft2(a) + qc * np.fft.fft2(b)) / d).real[r:r + R, c:c + C]
    return p - p.mean()


def py4dstem(row, column, reference="plane"):
    import py4DSTEM
    from py4DSTEM.process.phase import DPC
    q = 0.02
    with contextlib.redirect_stdout(io.StringIO()):
        cube = py4DSTEM.DataCube(np.ones(row.shape + (4, 4), np.float32))
        cube.calibration.set_R_pixel_size(1.0)
        cube.calibration.set_R_pixel_units("A")
        cube.calibration.set_Q_pixel_size(q)
        cube.calibration.set_Q_pixel_units("A^-1")
        dpc = DPC(cube, energy=300e3, verbose=False).preprocess(
            force_com_measured=[32 + f / (2 * np.pi * q) for f in (row, column)], force_com_rotation=0,
            force_com_transpose=False, fit_function=reference, plot_center_of_mass=False, plot_rotation=False)
        dpc.reconstruct(progress_bar=False)
    p = 2 * np.pi * np.asarray(dpc.object_phase, float)
    return p - p.mean()


def flat(p):
    y, x = np.indices(p.shape)
    m = np.c_[np.ones(p.size), y.ravel(), x.ravel()]
    return p - (m @ np.linalg.lstsq(m, p.ravel(), rcond=None)[0]).reshape(p.shape)


def cases(n):
    y, x = np.indices((n, n)).astype(float)

    def blob(s, cy, cx):
        t = np.exp(-((y - cy)**2 + (x - cx)**2) / (2 * s * s))
        return t, -(y - cy) / s**2 * t, -(x - cx) / s**2 * t

    k, u = 2 * np.pi / 8, (x - 0.45 * n) / 3
    return {
        "lattice, period 8": (np.cos(k * x) * np.cos(k * y), -k * np.cos(k * x) * np.sin(k * y), -k * np.sin(k * x) * np.cos(k * y)),
        "blob, sigma 10": blob(10, n / 2 - 3, n / 2 + 5),
        "blob, sigma 25": blob(25, n / 2 - 3, n / 2 + 5),
        "blob at the edge, sigma 15": blob(15, n / 2, 4),
        "step": (0.5 * (1 + np.tanh(u)), 0 * x, 0.5 / np.cosh(u)**2 / 3),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    maps = {
        "default": lambda a, b: fourier(a, b, 1e-4, False),
        "mirrored": lambda a, b: fourier(a, b, 0, True),
        "py4DSTEM, mean off": lambda a, b: py4dstem(a, b, "constant"),
        "mirrored, plane off": lambda a, b: fourier(flat(a), flat(b), 0, True),
        "py4DSTEM, plane off": py4dstem,
    }
    print(f"scan {n} x {n}: share of the true height")
    for name, (t, a, b) in cases(n).items():
        t = flat(t)
        print(f"  {name}:", ", ".join(f"{k} {(flat(f(a, b)) * t).sum() / (t * t).sum():.2f}" for k, f in maps.items()), flush=True)
    print("the same without taking a plane off the maps, their own means only")
    for name, (t, a, b) in cases(n).items():
        t = t - t.mean()
        print(f"  {name}: mirrored {(maps['mirrored'](a, b) * t).sum() / (t * t).sum():.2f}")
    noise = [0.01 * np.random.default_rng(seed).standard_normal((2, n, n)) for seed in range(8)]
    print("empty specimen, 0.01 rad a step of noise in each shift: scatter of the map in rad")
    print("  " + ", ".join(f"{k} {np.mean([f(*v).std() for v in noise[:3 if 'py4DSTEM' in k else 8]]):.4f}" for k, f in maps.items()))
    ramp = 0.05 * (np.arange(n) / (n - 1) - 0.5)
    a, b = np.broadcast_to(ramp[:, None], (n, n)), np.broadcast_to(ramp[None], (n, n))
    print("a slope of 0.05 rad a step from edge to edge left in the shifts: height of the map in rad")
    print("  " + ", ".join(f"{k} {np.ptp(maps[k](a, b)):.2f}" for k in ("default", "mirrored", "mirrored, plane off")))


main()
