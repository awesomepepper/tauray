#!/usr/bin/env python3
"""Single-GPU regeneration, with frozen runtime and explicit publication gates."""
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

BASE = Path('/data2/syq/stereo-oidn-quest3-d1-small-v1')
JOB = BASE / 'regeneration-20260914'
ORIGINAL = Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
RUNTIME = JOB / 'runtime'
PY = '/data2/syq/envs/stereo-oidn/bin/python'
OLD_RAW = BASE / 'formal-capture-dual-gpu-linux-v1'
NEW_RAW = BASE / 'formal-capture-single-gpu-fixed-20260914'
DATASET = Path('/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1')
SAMPLES = Path('/data1/syq/stereo-oidn-quest3-d1-small-v1/dataset-samples-linux-v1')
BACKUP = JOB / 'previous-metadata'
STATE = {}


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def status(stage, **kwargs):
    STATE.update(stage=stage, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kwargs)
    write_json(JOB / 'status.json', STATE)
    print(json.dumps(STATE), flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(label, args, disks=('/data2/syq',), cwd=RUNTIME):
    status(label, command=list(map(str, args)))
    with (JOB / 'commands.jsonl').open('a') as record:
        record.write(json.dumps({'stage': label, 'argv': list(map(str, args)), 'cwd': str(cwd)}) + '\n')
    with (JOB / (label + '.log')).open('w') as log:
        process = subprocess.Popen(list(map(str, args)), cwd=cwd, env=os.environ.copy(),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status(label, child_pid=process.pid, log=str(log.name))
        try:
            while process.poll() is None:
                for disk in disks:
                    if shutil.disk_usage(disk).free < 20 * 1024**3:
                        raise RuntimeError(f'Less than 20 GiB free on {disk}; stopping stage')
                time.sleep(10)
            if process.returncode:
                raise RuntimeError(f'{label} exited {process.returncode}; see {log.name}')
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise


def prepare():
    assert not RUNTIME.exists(), 'Do not rerun initialization over an existing runtime'
    assert DATASET.resolve() == DATASET and not DATASET.is_symlink()
    assert SAMPLES.resolve() == SAMPLES and not SAMPLES.is_symlink()
    assert (BASE / 'dataset-linux-v1').resolve() == DATASET
    assert (DATASET / 'samples').is_symlink() and (DATASET / 'samples').resolve() == SAMPLES
    assert OLD_RAW.resolve() == OLD_RAW and OLD_RAW.is_dir()
    assert not NEW_RAW.exists()
    BACKUP.mkdir()
    shutil.copytree(BASE / 'config', BACKUP / 'config')
    shutil.copy2(DATASET / 'dataset_manifest.json', BACKUP / 'dataset_manifest.json')
    old_experiment = OLD_RAW / 'stereo_oidn_quest3_d1_small_v1'
    # Small audit/log records only, never a purported full data backup.
    for path in old_experiment.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.jsonl', '.log'):
            target = BACKUP / 'capture' / path.relative_to(old_experiment)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    shutil.copytree(BASE / 'logs', BACKUP / 'logs')
    for name, command in {
        'working-tree.patch': ['git', 'diff', '--binary', 'HEAD'],
        'git-status.txt': ['git', 'status', '--short'],
        'git-head.txt': ['git', 'rev-parse', 'HEAD'],
    }.items():
        with (JOB / name).open('wb') as output:
            subprocess.run(command, cwd=ORIGINAL, stdout=output, check=True)
    RUNTIME.mkdir()
    for directory in ('src', 'shader', 'data', 'tools', 'test', 'research'):
        shutil.copytree(ORIGINAL / directory, RUNTIME / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
    (RUNTIME / 'build').mkdir()
    for filename in ('tauray', 'stereo-v21-metrics', 'CMakeCache.txt'):
        shutil.copy2(ORIGINAL / 'build' / filename, RUNTIME / 'build' / filename)
    fingerprint = {str(p.relative_to(RUNTIME)): digest(p)
                   for p in sorted(RUNTIME.rglob('*')) if p.is_file()}
    write_json(JOB / 'runtime-sha256.json', fingerprint)
    audits = [
        Path('/data2/syq/transfer/pt-restir-backup-20260910-euhkr9tu/stereo-oidn-rig-replay-data/final-audit.json'),
        Path('/data2/syq/transfer/runtime-fix-backup-20260912-ofjqoz3l/stereo-oidn-rig-replay-data/final-audit.json'),
    ]
    expected = {}
    for audit in audits:
        record = json.loads(audit.read_text())
        expected.update(record.get('final_patch_target_sha256', record.get('final_target_sha256', {})))
        shutil.copy2(audit, JOB / (audit.parents[1].name + '.json'))
    assert expected and all(digest(ORIGINAL / p) == value for p, value in expected.items()), 'Fix source checksum mismatch'
    profiles = {}
    for label, old_file in [('formal', 'renderer.json'), ('preflight', 'renderer-preflight.json')]:
        config = json.loads((BASE / 'config' / old_file).read_text())
        config['devices'] = [0]
        config['executable'] = str(RUNTIME / 'build/tauray')
        config['metrics_executable'] = str(RUNTIME / 'build/stereo-v21-metrics')
        # Freeze replay inputs as well as source and shader files.
        for scene in config['scenes']:
            old_replay = Path(scene['stereo_camera_replay'])
            scene['stereo_camera_replay'] = str(BACKUP / 'config' / old_replay.relative_to(BASE / 'config'))
        if label == 'preflight':
            # More informative than the previous 1-spp preflight, at 1% pixels.
            config['reference_spp'] = 64
            config['reference_chunk_spp'] = 64
        path = JOB / ('renderer-' + label + '-single-gpu.json')
        write_json(path, config)
        profiles[label] = path
    formal = json.loads(profiles['formal'].read_text())
    assert len(formal['scenes']) == 160 and formal['capture_algorithms'] == ['B', 'C']
    assert formal['seeds'] == [330001, 330002]
    assert not any('classroom' in s['name'] for s in formal['scenes'])
    write_json(JOB / 'provenance.json', {
        'git_head': (JOB / 'git-head.txt').read_text().strip(),
        'working_tree_patch_sha256': digest(JOB / 'working-tree.patch'),
        'runtime_inventory_sha256': digest(JOB / 'runtime-sha256.json'),
        'tauray_sha256': digest(RUNTIME / 'build/tauray'),
        'python': PY, 'devices': [0],
        'gpu_uuid': 'GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6',
        'dataset_entry': str(BASE / 'dataset-linux-v1/dataset_manifest.json'),
        'previous_data_backup': 'metadata only; payloads replaced after new capture quality gates',
        'seed_regression_original_exit': 0,
    })


def validate_capture(manifest_path, expected_samples, adaptive=False):
    import numpy as np
    from stereo_oidn.preprocess import read_exr, read_raw_rgba
    from stereo_oidn.io import read_manifest, CAPTURE_SCHEMA
    manifest = read_manifest(manifest_path, CAPTURE_SCHEMA)
    assert not manifest['planned'] and len(manifest['samples']) == expected_samples
    config = json.loads(Path(manifest['profile']['path']).read_text())
    assert config['devices'] == [0]
    files = {}
    for sample in manifest['samples']:
        for eye in ('left', 'right'):
            for field, record in sample['files'][eye].items():
                if record['path'].endswith('.exr'):
                    files[record['path']] = field
        for pair in sample['references']:
            for record in pair:
                files[record['path']] = 'reference'
    # Check raw values BEFORE preprocessing can replace NaNs with zeros.
    for index, (name, field) in enumerate(files.items(), 1):
        path = Path(name)
        values = (read_raw_rgba(path, config['width'], config['height'])[:3]
                  if field == 'reference' else read_exr(path))
        assert np.isfinite(values).all(), f'Non-finite values in {path}'
        if field in ('reference', 'beauty', 'albedo', 'confidence'):
            assert float(values.min()) >= -1e-6, f'Negative {field} in {path}'
        if field in ('reference', 'beauty'):
            assert np.count_nonzero(values > 1e-6) / values.size > .01, f'Black image: {path}'
        if index % 100 == 0:
            print(f'finite audit: {index}/{len(files)}', flush=True)
    for path in manifest_path.parent.rglob('command.json'):
        command = json.loads(path.read_text())
        if isinstance(command, list):
            devices = [x for x in command if isinstance(x, str) and x.startswith('--devices=')]
            assert devices == ['--devices=0'], (path, devices)
    quality = {'status': 'pass', 'samples': expected_samples, 'unique_images': len(files)}
    if adaptive:
        report = json.loads((manifest_path.parent / 'adaptive_reference_report.json').read_text())
        assert report['complete'] and report['state_count'] == 160
        failed = [s['scene'] if 'scene' in s else s for s in report['states'] if not s['passed']]
        quality['reference_failed_states'] = failed
        quality['status'] = 'fail' if failed else 'pass'
        write_json(JOB / 'formal-raw-quality.json', quality)
        assert not failed, f'{len(failed)} reference states failed convergence; no NPZ publication'
    else:
        write_json(JOB / 'preflight-raw-quality.json', quality)


def remove_exact(path):
    allowed = {OLD_RAW, SAMPLES, DATASET / 'geometry', DATASET / 'static'}
    assert path in allowed and not path.is_symlink() and path.resolve() == path
    assert path.is_dir()
    assert not any(p.is_symlink() for p in path.rglob('*')), f'Unexpected nested symlink: {path}'
    status('replacing-old-payload', deleting=str(path))
    shutil.rmtree(path)
    with (JOB / 'removed-payloads.jsonl').open('a') as record:
        record.write(json.dumps({'path': str(path), 'recoverable': False}) + '\n')


def main():
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                      PYTHONPATH=str(RUNTIME / 'research/stereo_oidn'),
                      TMPDIR=str(JOB / 'tmp'), XDG_CACHE_HOME=str(JOB / 'cache'))
    (JOB / 'tmp').mkdir(exist_ok=True)
    (JOB / 'cache').mkdir(exist_ok=True)
    if '--continue-after-regression' in sys.argv:
        # The original coordinator stopped before any capture or deletion.
        assert RUNTIME.is_dir() and not (JOB / 'preflight').exists() and not NEW_RAW.exists()
        status('waiting-existing-pt-restir-regression')
        while Path('/proc/824287/cmdline').exists():
            try:
                command = Path('/proc/824287/cmdline').read_bytes()
            except FileNotFoundError:
                break
            if b'pt_restir_gpu_regression.py' not in command:
                break
            time.sleep(10)
        assert 'All requested compatibility smoke tests passed.' in (JOB / 'compat-regression.log').read_text()
        assert 'All requested GPU regressions passed.' in (JOB / 'pt-restir-regression.log').read_text()
        inventory = json.loads((JOB / 'runtime-sha256.json').read_text())
        assert all(digest(RUNTIME / p) == h for p, h in inventory.items()), 'Frozen runtime changed'
    else:
        status('prepare')
        prepare()
    sys.path.insert(0, str(RUNTIME / 'research/stereo_oidn'))
    exe = RUNTIME / 'build/tauray'
    if '--continue-after-regression' not in sys.argv:
        run('compat-regression', [PY, '-B', RUNTIME / 'test/pt_restir_compat_smoke.py', exe,
                                 JOB / 'compat-regression', '--legacy-stereo'])
        run('pt-restir-regression', [PY, '-B', RUNTIME / 'test/pt_restir_gpu_regression.py', exe,
                                    JOB / 'pt-restir-regression'])
    preflight = JOB / 'renderer-preflight-single-gpu.json'
    preflight_root = JOB / 'preflight' / json.loads(preflight.read_text())['name']
    run('preflight-capture', [PY, '-B', '-m', 'stereo_oidn', 'capture', '--config', preflight,
                            '--repo', RUNTIME, '--output-root', JOB / 'preflight'])
    run('preflight-image-audit', [PY, '-B', RUNTIME / 'tools/audit_quest3_d1_preflight.py',
                                '--profile', preflight, '--experiment-root', preflight_root,
                                '--output-root', JOB / 'preflight-audit'])
    audit = json.loads((JOB / 'preflight-audit/preflight_reference_audit.json').read_text())
    assert audit['status'] == 'pass' and audit['passed_count'] == 160
    status('preflight-raw-audit')
    validate_capture(preflight_root / 'stereo_oidn_capture_manifest.json', 320)
    # Automated release is not a claim of human visual inspection.
    write_json(JOB / 'preflight-release.json', {
        'status': 'pass', 'review_type': 'automated-image-statistics-and-raw-finiteness',
        'human_visual_review': False,
        'audit_sha256': digest(JOB / 'preflight-audit/preflight_reference_audit.json'),
        'raw_audit_sha256': digest(JOB / 'preflight-raw-quality.json'),
    })
    # Retire the bad manifest but keep its payloads until the replacement passes.
    old_manifest = DATASET / 'dataset_manifest.json'
    assert digest(old_manifest) == digest(BACKUP / 'dataset_manifest.json')
    old_manifest.rename(DATASET / 'dataset_manifest.INVALID-pre-pt-restir-fix.json')
    write_json(DATASET / 'REGENERATION_IN_PROGRESS.json', {'job': str(JOB), 'old_data_invalid': True})
    formal = JOB / 'renderer-formal-single-gpu.json'
    experiment = NEW_RAW / json.loads(formal.read_text())['name']
    run('formal-capture', [PY, '-B', '-m', 'stereo_oidn', 'capture', '--config', formal,
                          '--repo', RUNTIME, '--output-root', NEW_RAW])
    status('formal-raw-audit')
    validate_capture(experiment / 'stereo_oidn_capture_manifest.json', 640, adaptive=True)
    for path in (OLD_RAW, SAMPLES, DATASET / 'geometry', DATASET / 'static'):
        remove_exact(path)
    SAMPLES.mkdir()
    run('formal-preprocess', [PY, '-B', '-m', 'stereo_oidn', 'preprocess', '--capture-manifest',
                             experiment / 'stereo_oidn_capture_manifest.json', '--output-root',
                             DATASET, '--repo', RUNTIME, '--split-seed', '20260830'],
        disks=('/data1/syq', '/data2/syq', '/data3/syq'))
    # Hide the emitted manifest until all archive hashes have been verified.
    published = DATASET / 'dataset_manifest.json'
    candidate = DATASET / 'dataset_manifest.pending-verification.json'
    published.rename(candidate)
    status('formal-dataset-verification')
    from stereo_oidn.dataset import verify_dataset_archives
    manifest = json.loads(candidate.read_text())
    records = manifest['samples']
    assert len(records) == 640
    assert collections.Counter(s['split'] for s in records) == {'train': 320, 'validation': 128, 'test': 192}
    assert collections.Counter(s['reuse'] for s in records) == {'on': 320, 'off': 320}
    assert not any('classroom' in s['scene'] for s in records)
    result = verify_dataset_archives(candidate)
    assert result['status'] == 'pass' and result['unique_archives'] == 960
    candidate.rename(published)
    (DATASET / 'REGENERATION_IN_PROGRESS.json').rename(JOB / 'completed-regeneration-marker.json')
    write_json(JOB / 'dataset-verification.json', result)
    status('complete', dataset=str(published), dataset_sha256=digest(published))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('failed', error=repr(error))
        raise
