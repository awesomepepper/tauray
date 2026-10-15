"""Verify complete low-resolution preprocessing including finite NPZ arrays."""
import collections
import json
import sys
from pathlib import Path
import numpy as np
from regenerate import JOB, RUNTIME, digest, write_json

sys.path.insert(0, str(RUNTIME / 'research/stereo_oidn'))
from stereo_oidn.dataset import verify_dataset_archives
from stereo_oidn.preprocess import read_exr

path = JOB / 'preflight-postfix-dataset/dataset_manifest.json'
manifest = json.loads(path.read_text())
result = verify_dataset_archives(path)
assert result['samples'] == 320 and result['unique_archives'] == 640, result
assert collections.Counter(s['split'] for s in manifest['samples']) == {'train':160, 'validation':64, 'test':96}
archives = {}
for sample in manifest['samples']:
    for field in ('sample_archive', 'geometry_archive', 'static_archive'):
        record = sample[field]
        source = Path(record['path'])
        if not source.is_absolute(): source = path.parent / source
        archives[source.resolve()] = record
arrays_checked = 0
for index, source in enumerate(archives, 1):
    with np.load(source, allow_pickle=False) as archive:
        for key in archive.files:
            values = archive[key]
            if np.issubdtype(values.dtype, np.floating):
                assert np.isfinite(values).all(), (source, key)
                arrays_checked += 1
    if index % 100 == 0: print(f'finite NPZ audit: {index}/{len(archives)}', flush=True)

# MASK changes coverage: locate actual new background pixels instead of assuming
# the old stochastic hole is still present at the same bathroom coordinates.
source_manifest = json.loads((JOB / 'preflight/stereo_oidn_quest3_d1_small_v1_preflight/stereo_oidn_capture_manifest.json').read_text())
processed_by_key = {(s['capture_scene'],s['reuse'],s['seed']):s for s in manifest['samples']}
background_pixels_checked = 0
for source_sample in source_manifest['samples']:
    processed = processed_by_key[(source_sample['scene'],source_sample['reuse'],source_sample['seed'])]
    archive_path = Path(processed['sample_archive']['path'])
    if not archive_path.is_absolute(): archive_path = path.parent / archive_path
    for eye_index, eye in enumerate(('left', 'right')):
        raw = read_exr(source_sample['files'][eye]['albedo']['path'])
        bad = np.any(np.isnan(raw), axis=0)
        if not bad.any(): continue
        with np.load(archive_path, allow_pickle=False) as archive:
            assert np.all(archive['albedo'][eye_index][:, bad] == 0)
        background_pixels_checked += int(bad.sum())
    if background_pixels_checked: break
quality = json.loads((JOB / 'preflight-raw-quality.json').read_text())
assert background_pixels_checked > 0 or quality['accepted_background_nan'].get('albedo_files',0)==0
result.update(finite_float_arrays=arrays_checked,
              former_nan_background_pixels_verified_zero=background_pixels_checked,
              dataset_manifest_sha256=digest(path))
write_json(JOB / 'preflight-npz-verification.json', result)
print(json.dumps(result, indent=2))
