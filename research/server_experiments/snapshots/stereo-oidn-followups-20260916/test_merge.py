"""Isolated tiny-NPZ integration test of the full 128+16 dataset publication."""
import copy
import importlib.util
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('f',ROOT/'followups.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
f.check_environment()
fixture=ROOT/'merge-test-fixtures';fixture.mkdir()
real_capture=f.read_manifest(f.SOURCE/'stereo_oidn_capture_manifest.json',f.CAPTURE_SCHEMA)
template=f.read_manifest(f.PREP/'dataset/states/bathroom-d1-p00/dataset_manifest.json',f.DATASET_SCHEMA)
roots=[fixture/'main128',fixture/'veach16'];dest=fixture/'training'
for root in roots:(root/'dataset/states').mkdir(parents=True)
(dest/'dataset').mkdir(parents=True)
for root,is_veach in zip(roots,(False,True)):
    cap=copy.deepcopy(real_capture)
    cap['scenes']=[s for s in cap['scenes'] if s['scene_family']!='breakfast-room' and (s['scene_family']=='veach-ajar')==is_veach]
    names={s['name']:s for s in cap['scenes']}
    cap['samples']=[s for s in cap['samples'] if s['scene'] in names]
    m=copy.deepcopy(template);m['samples']=[]
    m['split_policy']['scene_assignment']={s['scene_family']:s['split'] for s in cap['scenes']}
    m['split_policy']['capture_scene_assignment']={s['name']:s['split'] for s in cap['scenes']}
    m['geometry_contract']['exact_center_available']={'all':False,'per_scene':{s['scene_family']:False for s in cap['scenes']}}
    audit=[]
    for name,scene in names.items():
        state=root/'dataset/states'/name;state.mkdir()
        spp={'living-room':32768,'veach-ajar':65536}.get(scene['scene_family'],scene['reference_spp_by_frame']['16'])
        scene['reference_spp_by_frame']={'16':spp}
        static=state/'static.npz';geometry=state/'geometry.npz'
        np.savez(static,target=np.zeros((2,3,2,2),dtype=np.float32))
        np.savez(geometry,depth=np.ones((2,1,2,2),dtype=np.float32))
        for sample in [s for s in cap['samples'] if s['scene']==name]:
            sample['reference_spp']=spp
            archive=state/(sample['id']+'.npz');np.savez(archive,color=np.ones((2,3,2,2),dtype=np.float32))
            m['samples'].append(dict(id=sample['id'],scene=scene['scene_family'],capture_scene=name,seed=sample['seed'],frame=scene['pose_index'],reuse=sample['reuse'],split=scene['split'],reference_spp=spp,sample_archive=f.file_record(archive),static_archive=f.file_record(static),geometry_archive=f.file_record(geometry)))
        f.save(state/'verification.json',dict(status='pass',samples=4,finite=True,lossless_roundtrip=True))
        audit.append(dict(scene=name,passed=True,audits=[dict(passed=True,estimated_mean_psnr_asinh=51.,p99_relative_half_difference=.01)]))
    f.save(root/'reference-acceptance.json',dict(all_passed=True,states=audit))
    f.write_manifest(root/'selected-capture.json',cap)
    f.write_manifest(root/'dataset/dataset_manifest.json',m)

with patch.object(f,'PREP',roots[0]),patch.object(f,'VNPZ',roots[1]),patch.object(f,'TRAIN',dest),patch.object(f,'DATASET',dest/'dataset/dataset_manifest.json'),patch.object(f,'check_environment'),patch.object(f,'status'):
    # READY provenance references this fixture plan, never the real producer's plan.
    f.save(roots[0]/'plan.json',{'fixture':True})
    f.assemble_and_verify()
    ready=f.read(dest/'dataset/READY.json')
    assert ready['passed'] is True and ready['verification']['samples']==576 and ready['verification']['unique_archives']==864
    final=f.read_manifest(dest/'dataset/dataset_manifest.json',f.DATASET_SCHEMA)
    assert final['preparation_scope']['partial'] is False and final['preparation_scope']['veach_validation_pending'] is False
    assert not (dest/'dataset/dataset_manifest.pending.json').exists()
f.save(ROOT/'merge-selftest.json',dict(passed=True,utc=f.now(),fixture_only=True,actual_gpu_used=False,production_dataset_written=False,verified_archives=864,samples=576,states=144,driver_sha256=f.sha(ROOT/'followups.py'),test_sha256=f.sha(Path(__file__))))
print(f.read(ROOT/'merge-selftest.json'))
