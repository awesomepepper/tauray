"""Check V1's compulsory, budgeted and saturated refresh masks on a static camera."""
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from validate_ssc import parse_stats, VALIDATION_ERROR


def measure(executable, scene, directory, rate, feedback, worklist, slots=1):
    width, height = 97, 101
    command = [
        str(executable), '--preset=ssc-restir', '--devices=0', '--display=headless',
        '--replay=on', '--frames=20', '--warmup-frames=4', '--filetype=none',
        '--headless=' + str(directory / 'frame'), '--validation=on',
        f'--width={width}', f'--height={height}', f'--ssc-restir.slots={slots}',
        f'--ssc-restir.target-density={slots}', '--ssc-restir.density-tolerance=0',
        '--ssc-restir.debug-stats=on', f'--ssc-restir.shading-rate={rate}',
        f'--ssc-restir.material-feedback={feedback}', f'--ssc-restir.worklist-mode={worklist}',
        str(scene),
    ]
    result = subprocess.run(command, capture_output=True, encoding='utf8', errors='replace',
                            timeout=180, cwd=Path(__file__).resolve().parents[1])
    log = result.stdout + result.stderr
    if result.returncode or VALIDATION_ERROR.search(log):
        raise RuntimeError(log)
    records = [r for r in parse_stats(log) if r['gpu_ready'] and r['frame'] >= 10]
    assert len(records) >= 8
    for record in records:
        assert record['shade_selected'] == record['shade_evaluated']
        assert record['shade_selected'] <= record['visible_samples']
        assert record['worklist_overflow'] == record['nonfinite_radiance'] == 0
        if rate >= 1:
            assert record['shade_selected'] == record['visible_samples']
    return statistics.mean(r['shade_selected'] for r in records) / (width * height)


if __name__ == '__main__':
    exe, scene = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        compulsory = measure(exe, scene, folder, 0, 'off', 'explicit')
        # The static scene leaves room for optional updates.
        assert compulsory < .65, compulsory
        for feedback, worklist in [('on', 'explicit'), ('off', 'direct')]:
            actual = measure(exe, scene, folder, .7, feedback, worklist)
            assert abs(actual - .7) < .025, actual
        measure(exe, scene, folder, 16, 'on', 'explicit')
        # Exercise concurrent slot ranges and partial 16x16 tiles together.
        updates = measure(exe, scene, folder, 16, 'on', 'explicit', slots=16)
        assert updates > 1, updates
