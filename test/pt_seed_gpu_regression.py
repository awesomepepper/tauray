"""Opt-in PT seed regression: python pt_seed_gpu_regression.py EXE OUTPUT_DIR.

Requires numpy and a ray-tracing GPU. Uses opaque surfaces, point film and no
TAA so camera/alpha randomness cannot hide an ignored path-sampling seed.
Nonidentical images are necessary, not proof of statistical independence.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from pt_restir_gpu_regression import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    scene = fixture(root, 'partial', count=2, partial=True)
    summary = {}

    def run(name, sampler, seed, spp, eyes=1, per_pass=16):
        dest = root / name
        dest.mkdir()
        cmd = [str(args.exe.resolve()), '--renderer=path-tracer',
               '--display=headless', '--devices=0', '--width=96', '--height=64',
               f'--camera-grid={eyes},1,0,0', '--denoiser=none',
               '--tonemap=linear', '--exposure=1', '--taa.sequence-length=1',
               '--film=point', '--force-double-sided=on', '--max-ray-depth=8',
               f'--rng-seed={seed}', f'--sampler={sampler}', '--frames=1',
               f'--samples-per-pixel={spp}', f'--samples-per-pass={min(spp, per_pass)}',
               '--filetype=raw', '--format=rgba32', f'--headless={dest / "frame"}',
               '--validation=off', '--timing=on', f'--timing-output={dest / "timing.txt"}',
               str(scene)]
        (dest / 'command.json').write_text(json.dumps(cmd, indent=2))
        with (dest / 'render.log').open('w') as log:
            subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180, check=True)
        log = (dest / 'render.log').read_text()
        assert not re.search(r'Validation Error|SYNC-HAZARD|VUID-', log), name
        files = sorted(dest.glob('*.raw'))
        assert files, name + ': no output'
        rgb = np.concatenate([np.fromfile(p, '<f4').reshape(-1, 64, 96, 4)[..., :3]
                              for p in files]).astype(np.float64)
        assert rgb.shape == (eyes, 64, 96, 3), (name, rgb.shape)
        assert np.isfinite(rgb).all() and (rgb >= 0).all(), name
        summary[name] = {'spp': spp, 'seed': seed, 'mean': float(rgb.mean())}
        (root / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(name, summary[name], flush=True)
        return rgb

    for sampler in ('sobol-z3', 'sobol-z2'):
        a = run(sampler + '-zero', sampler, 0, 1)
        repeat = run(sampler + '-repeat', sampler, 0, 1)
        np.testing.assert_array_equal(a, repeat)
        b = run(sampler + '-seed17', sampler, 17, 1)
        c = run(sampler + '-seed987', sampler, 987, 1)
        for lhs, rhs in ((a, b), (a, c), (b, c)):
            assert np.count_nonzero(lhs != rhs) > 100, sampler + ': seed did not change path samples'
        np.testing.assert_array_equal(b, run(sampler + '-repeat17', sampler, 17, 1))
        eyes = run(sampler + '-eyes', sampler, 0, 1, eyes=2)
        np.testing.assert_array_equal(eyes[:1], a)
        assert np.count_nonzero(eyes[0] != eyes[1]) > 100, sampler + ': identical viewport streams'
        # A different dispatch batch size must not change sample indexing.
        low = run(sampler + '-64-a', sampler, 17, 64)
        batch = run(sampler + '-64-batch', sampler, 17, 64, per_pass=8)
        np.testing.assert_allclose(low, batch, rtol=.002, atol=2e-5)
        high = run(sampler + '-1024-a', sampler, 17, 1024)
        other = run(sampler + '-1024-b', sampler, 987, 1024)
        assert np.count_nonzero(high != other) > 100, sampler + ': identical accumulated streams'
        reference = run(sampler + '-reference', sampler, 0, 8192)
        # Whole-image error, not just mean brightness. This is a convergence
        # smoke test, not a claim that the finite reference is ground truth.
        errors = [float(np.mean((x - reference) ** 2)) for x in (b, low, high)]
        summary[sampler + '-mse'] = errors
        assert errors[2] < errors[0] * .25, (sampler, errors)
        assert errors[2] < errors[1], (sampler, errors)
        (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('All seed regressions passed.', flush=True)


if __name__ == '__main__':
    main()
