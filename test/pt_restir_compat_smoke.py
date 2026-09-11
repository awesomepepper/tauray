"""Opt-in headless/legacy smoke: python pt_restir_compat_smoke.py EXE OUTPUT.

Add --legacy-stereo for builds with TAURAY_ENABLE_LEGACY_STEREO. Requires numpy
and Vulkan validation layers. This tests startup, synchronization and finite
images, not legacy stereo estimator accuracy.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--legacy-stereo', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env['VK_LAYER_ENABLES'] = 'VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT'

    def run(name, extra):
        dest = root / name
        dest.mkdir()
        cmd = [str(args.exe.resolve()), '--devices=0', '--width=65', '--height=67',
               '--frames=3', '--validation=on', '--denoiser=none',
               '--taa.sequence-length=1', '--tonemap=linear', '--filetype=none',
               # Deliberately no directory component; with filetype=none this
               # exercises prefix handling without writing into the worktree.
               '--headless=compat-basename-probe', *extra, str(repo / 'test/test.glb')]
        (dest / 'command.json').write_text(json.dumps(cmd, indent=2))
        with (dest / 'render.log').open('w') as log:
            subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180, check=True)
        log = (dest / 'render.log').read_text()
        assert not re.search(r'Validation Error|SYNC-HAZARD|VUID-', log), name
        print(name + ' passed', flush=True)

    run('basename-pt', ['--renderer=path-tracer', '--samples-per-pixel=1', '--samples-per-pass=1'])
    run('basename-restir', ['--renderer=restir', '--restir.shift-mapping-type=hybrid-shift'])
    if args.legacy_stereo:
        for spatial in (0, 2):
            name = f'legacy-spatial{spatial}'
            run(name, ['--renderer=stereo-restir', '--camera-grid=2,1,0.065,0',
                       '--frames=8', '--restir.temporal-reuse=on',
                       '--restir.shift-mapping-type=hybrid-shift',
                       f'--restir.spatial-samples={spatial}', '--filetype=raw', '--format=rgba32',
                       f'--headless={root / name / "frame"}'])
            images = sorted((root / name).glob('*.raw'))
            assert len(images) == 16, (name, len(images))
            for path in images:
                rgb = np.fromfile(path, '<f4').reshape(67, 65, 4)[..., :3]
                assert np.isfinite(rgb).all() and (rgb >= 0).all(), str(path)
    print('All requested compatibility smoke tests passed.', flush=True)


if __name__ == '__main__':
    main()
