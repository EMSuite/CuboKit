"""Pinned Parallax.reconstruct oracle for its `reset` argument: a second call goes on from the first one's result.
Real py4DSTEM, on the cube of the first case of reconstruct.json. From the clone root:
  python -I -B tools/parallax/continue_pins.py
On an x86 Mac or Linux machine with AVX2, NumPy's default argsort does not keep the order of equal radii and the script stops
at `check_ties`; NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL AVX512_SPR" (those of them the machine has) gives the
stable order that Apple Silicon has. It also asserts that `reset=True` equals a fresh start.
The second case is large enough to be split over the cores (49 x 49 padded pixels) and its image is rolled by whole pixels between
the two calls, so the second one's shifts have a median to be centred by. Its cube is made from integers, which the Swift test repeats exactly.
"""
import json
from pathlib import Path
import runpy
pins = runpy.run_path(str(Path(__file__).with_name('reconstruct_pins.py')))
ROOT, VERSIONS, np, sig, new, reconstruct = (pins[k] for k in ('ROOT', 'VERSIONS', 'np', 'sig', 'new', 'reconstruct'))

STEPS = [dict(max_alignment_bin=2, num_iter_at_min_bin=1),
         dict(alignment_bin_values=[2, 1], regularize_shifts=True, regularizer_matrix_size=(2, 1), centered_alignment_bins=True)]
folder = ROOT / 'Tests/CuboParallaxTests/Fixtures'
first = json.loads((folder / 'reconstruct.json').read_text())['cases'][0]
cube = np.array(first['cube'], dtype=np.float32).reshape(first['scan'] + first['detector'])

def prepared():
    return new(cube, tuple(first['padding']), first['reciprocalSampling']).preprocess(
        threshold_intensity=first['threshold'], edge_blend=first['edgeBlend'], plot_average_bf=False)

p, bins = prepared(), []
for options in STEPS:
    b = pins['schedule'](p, options)
    pins['check_ties'](p, b, options.get('centered_alignment_bins', False))
    bins += b.tolist()
    reconstruct(p, **options)       # `reset` is None: the second call goes on (and warns that it does)
assert len(p.error_iterations) == len(bins)
stack = np.asarray(p._stack_BF_shifted)
out = dict(versions=VERSIONS, case=first['name'], steps=[{k: list(v) if isinstance(v, tuple) else v for k, v in o.items()} for o in STEPS],
           bins=bins, shifts=sig(p._xy_shifts), image=sig(p._recon_BF), mask=sig(p._recon_mask), errors=[float(e) for e in p.error_iterations],
           stackNorms=[float(np.linalg.norm(s.astype(np.float64))) for s in stack], maskSum=float(np.asarray(p._stack_mask, np.float64).sum()))

fresh = prepared()
reconstruct(fresh)
reconstruct(p, reset=True)
assert sig(p._recon_BF) == sig(fresh._recon_BF) and p.error_iterations == fresh.error_iterations, 'reset=True is not a fresh start'

SCAN, PADDING, ROLL, STRIDE = (45, 41), (4, 8), (3, -2), 11
state, noise = 7, np.zeros(SCAN, dtype=np.int64)
for i in range(noise.size):
    state = (state * 1664525 + 1013904223) % (1 << 32)
    noise.ravel()[i] = state >> 16
smooth = sum(np.roll(noise, (a, b), axis=(0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))
planted = np.full(SCAN + (6, 6), 1 / 128, dtype=np.float32)
for a in range(-2, 3):
    for b in range(-2, 3):
        if a * a + b * b <= 4:
            planted[:, :, a + 2, b + 2] = 1 + np.roll(smooth, (a, 2 * b), axis=(0, 1)) / (1 << 20)      # exact in float32
q = new(planted, PADDING, .08).preprocess(threshold_intensity=.5, edge_blend=4., plot_average_bf=False)
pins['check_ties'](q, pins['schedule'](q, {}), False)
reconstruct(q)
q._recon_BF = np.roll(q._recon_BF, ROLL, axis=(0, 1))
rolls, roll = [], np.roll
np.roll = lambda array, shift, axis=None: (rolls.append([int(v) for v in np.ravel(shift)]), roll(array, shift, axis=axis))[1]
reconstruct(q, regularize_shifts=True)       # the Bernstein basis holds a common shift, the reciprocal vectors do not
np.roll = roll
assert any(any(r) for r in rolls), 'no shift was centred'
stack = np.asarray(q._stack_BF_shifted)
out['rolled'] = dict(scan=SCAN, padding=PADDING, edgeBlend=4., roll=ROLL, stride=STRIDE, bins=pins['schedule'](q, {}).tolist() * 2,
                     shifts=sig(q._xy_shifts), image=sig(np.ravel(q._recon_BF)[::STRIDE]), mask=sig(np.ravel(q._recon_mask)[::STRIDE]),
                     errors=[float(e) for e in q.error_iterations], stackNorms=[float(np.linalg.norm(s.astype(np.float64))) for s in stack],
                     maskSum=float(np.asarray(q._stack_mask, np.float64).sum()))
print('rolled', q._recon_BF.shape, rolls, [round(e, 5) for e in q.error_iterations], 'max |shift|', float(np.abs(q._xy_shifts).max()))

destination = folder / 'continue.json'
destination.write_text(json.dumps(out, separators=(',', ':')) + '\n')
print(bins, [round(e, 5) for e in out['errors']], destination.stat().st_size)
