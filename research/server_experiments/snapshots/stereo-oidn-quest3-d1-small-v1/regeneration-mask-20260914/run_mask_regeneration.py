#!/usr/bin/env python3
"""Restart the Rig corpus from the validated MASK build; GPU 0 only."""
import collections
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import regenerate as p

PREVIOUS = p.BASE / 'regeneration-20260914'
INTERRUPTED_RAW = p.BASE / 'formal-capture-single-gpu-fixed-20260914'
VALIDATION = Path('/data2/syq/validation/mask-validation-20260914-qj0bvaz1')
RIG_VALIDATION = VALIDATION / 'stereo-oidn-rig-replay-data'
PATCH = Path('/data2/syq/transfer/mask-fix-20260914-230908/stereo-oidn-rig-replay-data.patch')
REMOVABLE = (p.OLD_RAW, INTERRUPTED_RAW, p.SAMPLES, p.DATASET / 'geometry', p.DATASET / 'static')


def now():
    return p.datetime.datetime.now(p.datetime.timezone.utc).isoformat()


def old_manifest_check():
    old = p.DATASET / 'dataset_manifest.INVALID-pre-pt-restir-fix.json'
    assert not (p.DATASET / 'dataset_manifest.json').exists(), 'A dataset has been republished; inspect before overwrite'
    assert p.digest(old) == p.digest(PREVIOUS / 'previous-metadata/dataset_manifest.json')
    assert (p.BASE / 'dataset-linux-v1').resolve() == p.DATASET
    assert (p.DATASET / 'samples').is_symlink() and (p.DATASET / 'samples').resolve() == p.SAMPLES


def snapshot_metadata(source, destination):
    assert source.resolve() == source and source.is_dir() and not source.is_symlink()
    assert not any(x.is_symlink() for x in source.rglob('*'))
    total_bytes = 0
    for path in source.rglob('*'):
        if not path.is_file(): continue
        total_bytes += path.stat().st_size
        if path.suffix in ('.json', '.jsonl', '.log'):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return total_bytes


def prepare():
    assert not p.RUNTIME.exists() and not p.NEW_RAW.exists()
    old_manifest_check()
    subprocess.run(['git', 'apply', '--reverse', '--check', str(PATCH)], cwd=p.ORIGINAL, check=True)
    proof = json.loads((RIG_VALIDATION / 'build-provenance.json').read_text())
    assert p.digest(p.ORIGINAL / 'build/tauray') == proof['binary_sha256']
    assert all(p.digest(p.ORIGINAL / name) == value for name, value in proof['shader_sha256'].items())
    results = json.loads((VALIDATION / 'gpu-results.json').read_text())
    successful = {r['test'] for r in results if r['repo']=='stereo-oidn-rig-replay-data' and r['exit']==0}
    assert {'mask','seed','pt-restir','compat'} <= successful
    p.BACKUP.mkdir()
    shutil.copytree(PREVIOUS / 'previous-metadata/config', p.BACKUP / 'config')
    shutil.copy2(PREVIOUS / 'previous-metadata/dataset_manifest.json', p.BACKUP / 'dataset_manifest.json')
    sizes = {str(root): snapshot_metadata(root, p.BACKUP / root.name) for root in (p.OLD_RAW, INTERRUPTED_RAW)}
    for name in ('status.json','formal-launch.json','provenance.json','pipeline.log','formal-capture.log'):
        shutil.copy2(PREVIOUS / name, p.BACKUP / ('interrupted-' + name))
    for name in ('SERVER_MASK_REPORT.md','gpu-results.json','final-state.json'):
        shutil.copy2(VALIDATION / name, p.JOB / name)
    shutil.copy2(RIG_VALIDATION / 'build-provenance.json', p.JOB / 'validated-build-provenance.json')
    shutil.copy2(PATCH, p.JOB / 'mask-source.patch')
    for name, command in {
        'working-tree.patch':['git','diff','--binary','HEAD'],
        'git-status.txt':['git','status','--short'],
        'git-head.txt':['git','rev-parse','HEAD'],
    }.items():
        with (p.JOB / name).open('wb') as output:
            subprocess.run(command,cwd=p.ORIGINAL,stdout=output,check=True)
    p.RUNTIME.mkdir()
    for directory in ('src','shader','data','tools','test','research'):
        shutil.copytree(p.ORIGINAL / directory,p.RUNTIME / directory,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
    (p.RUNTIME / 'build').mkdir()
    for name in ('tauray','stereo-v21-metrics','CMakeCache.txt'):
        shutil.copy2(p.ORIGINAL / 'build' / name,p.RUNTIME / 'build' / name)
    inventory = {str(f.relative_to(p.RUNTIME)):p.digest(f) for f in sorted(p.RUNTIME.rglob('*')) if f.is_file()}
    p.write_json(p.JOB / 'runtime-sha256.json',inventory)
    assert p.digest(p.RUNTIME / 'build/tauray') == proof['binary_sha256']
    assert all(p.digest(p.RUNTIME / name)==value for name,value in proof['shader_sha256'].items())
    for label in ('formal','preflight'):
        config=json.loads((PREVIOUS / f'renderer-{label}-single-gpu.json').read_text())
        assert config['devices']==[0] and len(config['scenes'])==160
        assert config['capture_algorithms']==['B','C']
        config['executable']=str(p.RUNTIME / 'build/tauray')
        config['metrics_executable']=str(p.RUNTIME / 'build/stereo-v21-metrics')
        for scene in config['scenes']:
            assert 'classroom' not in scene['name']
            relative=Path(scene['stereo_camera_replay']).relative_to(PREVIOUS / 'previous-metadata/config')
            scene['stereo_camera_replay']=str(p.BACKUP / 'config' / relative)
        p.write_json(p.JOB / f'renderer-{label}-single-gpu.json',config)
    p.write_json(p.JOB / 'preparation.json',{
        'created_utc':now(),'patch_source':'96e123f','server_head':(p.JOB / 'git-head.txt').read_text().strip(),
        'dirty':True,'binary_sha256':proof['binary_sha256'],'patch_sha256':p.digest(PATCH),
        'source_thread':'codex://threads/01a08201-0517-7fd0-9793-40a1a098cbb4',
        'runtime_inventory_sha256':p.digest(p.JOB / 'runtime-sha256.json'),
        'superseded_raw_bytes':sizes,'prior_full_gpu_tests_verified':sorted(successful),
        'python':p.PY,'gpu_uuid':'GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6',
        'known_limits':['9 CTest image comparisons lack compare','Rig raw view residual about 4.2e-5','formal reference convergence still required'],
    })
    old_state=json.loads((PREVIOUS / 'status.json').read_text())
    old_state.update(stage='cancelled-superseded-by-mask-fix',updated_utc=now(),successor=str(p.JOB),
                     reason='User requested stop and regenerate using MASK-fixed renderer; process group terminated')
    p.write_json(PREVIOUS / 'status.json',old_state)
    p.write_json(p.DATASET / 'REGENERATION_IN_PROGRESS.json',{'job':str(p.JOB),'old_data_invalid':True,'supersedes':str(PREVIOUS)})
    p.status('prepared-new-mask-runtime')


def remove_superseded(path):
    assert path in REMOVABLE and path.resolve()==path and path.is_dir() and not path.is_symlink()
    assert not any(f.is_symlink() for f in path.rglob('*'))
    old_manifest_check()
    p.status('removing-superseded-payload',deleting=str(path))
    shutil.rmtree(path)
    with (p.JOB / 'removed-payloads.jsonl').open('a') as log:
        log.write(json.dumps({'path':str(path),'utc':now(),'recoverable':False,'metadata_backup':str(p.BACKUP)})+'\n')


def verify_npz(path,expected_samples,expected_archives):
    import numpy as np
    from stereo_oidn.dataset import verify_dataset_archives
    result=verify_dataset_archives(path)
    assert result['samples']==expected_samples and result['unique_archives']==expected_archives
    m=json.loads(path.read_text())
    scale=expected_samples//320
    assert collections.Counter(s['split'] for s in m['samples'])=={'train':160*scale,'validation':64*scale,'test':96*scale}
    assert collections.Counter(s['reuse'] for s in m['samples'])=={'on':expected_samples//2,'off':expected_samples//2}
    assert not any('classroom' in s['scene'] for s in m['samples'])
    sources=set()
    for sample in m['samples']:
        for field in ('sample_archive','geometry_archive','static_archive'):
            f=Path(sample[field]['path']);sources.add(f if f.is_absolute() else path.parent/f)
    count=0
    for index,f in enumerate(sorted(sources),1):
        with np.load(f,allow_pickle=False) as archive:
            for key in archive.files:
                a=archive[key]
                if np.issubdtype(a.dtype,np.floating):
                    assert np.isfinite(a).all(),(str(f),key)
                    count+=1
        if index%100==0:print(f'NPZ finite: {index}/{len(sources)}',flush=True)
    result.update(finite_float_arrays=count,manifest_sha256=p.digest(path))
    p.write_json(p.JOB / ('preflight-npz-verification.json' if expected_samples==320 else 'dataset-verification.json'),result)


def main():
    os.environ.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(p.RUNTIME/'research/stereo_oidn'),TMPDIR=str(p.JOB/'tmp'),XDG_CACHE_HOME=str(p.JOB/'cache'))
    # Pin physical GPU 0 even if enumeration is influenced by the other task.
    os.environ.update(DRI_PRIME='pci-0000_d5_00_0',MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE='1',
                      CUDA_VISIBLE_DEVICES='GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6')
    for name in ('tmp','cache'):(p.JOB/name).mkdir(exist_ok=True)
    if '--prepare-only' in sys.argv:
        prepare();return
    assert (p.JOB/'preparation.json').is_file() and not p.NEW_RAW.exists()
    inventory=json.loads((p.JOB/'runtime-sha256.json').read_text())
    assert all(p.digest(p.RUNTIME/name)==h for name,h in inventory.items())
    old_manifest_check()
    sys.path.insert(0,str(p.RUNTIME/'research/stereo_oidn'))
    p.run('background-audit-tests',[p.PY,'-B',p.JOB/'test_background_audit.py'])
    p.run('mask-gpu0-guides',[p.PY,'-B',p.RUNTIME/'test/material_mask_gpu_regression.py',
                             p.RUNTIME/'build/tauray',p.JOB/'mask-gpu0-guides','--section','guides'])
    # Both discarded generations are metadata-backed and explicitly superseded.
    for path in (p.OLD_RAW,INTERRUPTED_RAW):remove_superseded(path)
    preflight=p.JOB/'renderer-preflight-single-gpu.json'
    root=p.JOB/'preflight'/json.loads(preflight.read_text())['name']
    p.run('preflight-capture',[p.PY,'-B','-m','stereo_oidn','capture','--config',preflight,'--repo',p.RUNTIME,'--output-root',p.JOB/'preflight'])
    p.run('preflight-image-audit',[p.PY,'-B',p.RUNTIME/'tools/audit_quest3_d1_preflight.py','--profile',preflight,'--experiment-root',root,'--output-root',p.JOB/'preflight-audit'])
    audit=json.loads((p.JOB/'preflight-audit/preflight_reference_audit.json').read_text())
    assert audit['status']=='pass' and audit['passed_count']==160
    p.status('preflight-raw-audit');p.validate_capture(root/'stereo_oidn_capture_manifest.json',320)
    p.run('preflight-preprocess',[p.PY,'-B','-m','stereo_oidn','preprocess','--capture-manifest',root/'stereo_oidn_capture_manifest.json',
        '--repo',p.RUNTIME,'--output-root',p.JOB/'preflight-postfix-dataset','--split-seed','20260830'])
    p.run('preflight-npz-check',[p.PY,'-B',p.JOB/'verify_preflight_npz.py'])
    assert json.loads((p.JOB/'preflight-npz-verification.json').read_text())['status']=='pass'
    assert all(p.digest(p.RUNTIME/name)==h for name,h in inventory.items())
    assert shutil.disk_usage('/data2/syq').free>150*1024**3,'Insufficient free space for formal RAW'
    formal=p.JOB/'renderer-formal-single-gpu.json'
    experiment=p.NEW_RAW/json.loads(formal.read_text())['name']
    p.write_json(p.JOB/'formal-launch.json',{'utc':now(),'argv':sys.argv,'driver_sha256':p.digest(Path(__file__)),
        'config_sha256':p.digest(formal),'binary_sha256':p.digest(p.RUNTIME/'build/tauray'),
        'runtime_inventory_sha256':p.digest(p.JOB/'runtime-sha256.json')})
    p.run('formal-capture',[p.PY,'-B','-m','stereo_oidn','capture','--config',formal,'--repo',p.RUNTIME,'--output-root',p.NEW_RAW])
    p.status('formal-raw-audit');p.validate_capture(experiment/'stereo_oidn_capture_manifest.json',640,adaptive=True)
    for path in (p.SAMPLES,p.DATASET/'geometry',p.DATASET/'static'):remove_superseded(path)
    p.SAMPLES.mkdir()
    p.run('formal-preprocess',[p.PY,'-B','-m','stereo_oidn','preprocess','--capture-manifest',experiment/'stereo_oidn_capture_manifest.json',
        '--repo',p.RUNTIME,'--output-root',p.DATASET,'--split-seed','20260830'],disks=('/data1/syq','/data2/syq','/data3/syq'))
    published=p.DATASET/'dataset_manifest.json';candidate=p.DATASET/'dataset_manifest.pending-verification.json'
    assert not candidate.exists();published.rename(candidate)
    p.status('formal-dataset-verification');verify_npz(candidate,640,960)
    candidate.rename(published)
    (p.DATASET/'REGENERATION_IN_PROGRESS.json').rename(p.JOB/'completed-regeneration-marker.json')
    p.status('complete',dataset=str(published),dataset_sha256=p.digest(published))


if __name__=='__main__':
    with (p.JOB/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except BaseException as error:
            p.status('failed',error=repr(error));raise
