"""Compare compact candidate-parallel and direct spatial reuse on the first camera frame."""
from array import array
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from validate_ssc import VALIDATION_ERROR


def render(exe, scene, directory, mode, worklist):
    width, height = 67, 71  # Partial screen tile and partial compact workgroup.
    command = [
        str(exe), '--preset=ssc-restir', '--display=headless', '--devices=0',
        '--validation=on', '--replay=on', '--frames=1', '--warmup-frames=0',
        f'--width={width}', f'--height={height}', '--filetype=raw', '--format=rgb32',
        '--tonemap=linear', f'--headless={directory / "frame"}', '--rng-seed=20260804',
        f'--ssc-restir.worklist-mode={worklist}', f'--ssc-restir.spatial-mode={mode}',
        '--ssc-restir.spatial-samples=4', '--ssc-restir.adaptive-spatial-samples=2',
        str(scene),
    ]
    proc = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], capture_output=True,
                          encoding='utf8', errors='replace', timeout=180)
    log = proc.stdout + proc.stderr
    if proc.returncode or VALIDATION_ERROR.search(log):
        raise RuntimeError(log)
    frame, = directory.glob('*.raw')
    rgba = array('f')
    with frame.open('rb') as stream:
        rgba.fromfile(stream, width * height * 4)
    return [v for i, v in enumerate(rgba) if i % 4 != 3]


if __name__ == '__main__':
    exe = Path(sys.argv[1]).resolve()
    scene = Path(__file__).with_name('test.glb')
    for mode in ('restir', 'baseline-lattice', 'baseline-lattice-adaptive'):
        images = []
        for worklist in ('direct', 'explicit'):
            with tempfile.TemporaryDirectory() as temp:
                images.append(render(exe, scene, Path(temp), mode, worklist))
        direct, parallel = images
        assert all(math.isfinite(v) for image in images for v in image)
        energy = sum(v * v for v in direct)
        assert energy > 0
        relative_rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(direct, parallel)) / energy)
        assert relative_rmse < .01, (mode, relative_rmse)
