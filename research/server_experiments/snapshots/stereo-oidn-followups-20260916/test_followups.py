"""Read-only/isolated tests: no GPU use, no scheduling, no production data writes."""
import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('f',ROOT/'followups.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
checks=[]

def expect_failure(call,label):
    try:call()
    except (AssertionError,RuntimeError):checks.append(label)
    else:raise AssertionError('Expected failure: '+label)

f.check_environment();checks.append('frozen_code_inputs_and_configs_authenticated')

with patch.object(f,'read',return_value={'stage':'rendering','completed_jobs':27}),patch.object(f,'gpu_idle',side_effect=AssertionError('must not inspect gpu yet')):
    assert f.reference_ready()[0] is False;checks.append('incomplete_reference_does_not_trigger')
with patch.object(f,'read',return_value={'stage':'failed'}):expect_failure(f.reference_ready,'failed_reference_blocks')
st={'stage':'complete-awaiting-review','completed_jobs':28,'completed_states':14}
result={'source_unchanged':True,'all_16_passed':True,'passed_count':14,'states':[{'after':{'passed':True}}]*14}
prior={'passed_count':2,'source_unchanged':True}
bad=copy.deepcopy(result);bad['all_16_passed']=False
with patch.object(f,'read',side_effect=[st,bad]):expect_failure(f.reference_ready,'failed_reference_acceptance_blocks')
for idle in (False,True):
    with patch.object(f,'read',side_effect=[st,result,prior]),patch.object(f,'unlocked',return_value=True),patch.object(f,'gpu_idle',return_value=(idle,{})):
        assert f.reference_ready()[0] is idle;checks.append('gpu_idle_trigger_'+str(idle))
with patch.object(f,'read',side_effect=[st,result,prior]),patch.object(f,'unlocked',return_value=False):
    assert f.reference_ready()[0] is False;checks.append('reference_lock_blocks')

with patch.object(f,'read',side_effect=[{'stage':'preprocessing','completed_states':127},{'stage':'complete','completed_states':16}]):
    assert f.preprocessing_ready()[0] is False;checks.append('partial_preprocessing_blocks_training')
with patch.object(f,'read',side_effect=[{'stage':'failed'},{'stage':'complete'}]):expect_failure(f.preprocessing_ready,'failed_preprocessing_blocks_training')
ar={'passed':True,'originals_unchanged':True,'verification':{'samples':512},'smoke':{j['model']:{'passed':True} for j in f.JOBS.values()}}
br={'passed':True,'source_unchanged':True,'completed_states':16,'samples':64}
with patch.object(f,'read',side_effect=[{'stage':'complete-awaiting-review'},{'stage':'complete'},ar,br]),patch.object(f,'unlocked',return_value=True):
    assert f.preprocessing_ready()[0] is True;checks.append('both_complete_and_smoke_pass_triggers')
ar_bad=copy.deepcopy(ar);ar_bad['smoke'][f.JOBS['c']['model']]['passed']=False
with patch.object(f,'read',side_effect=[{'stage':'complete-awaiting-review'},{'stage':'complete'},ar_bad,br]):expect_failure(f.preprocessing_ready,'failed_smoke_blocks_training')

# Build a metadata-only 144-state grid from the real source; no new image data.
capture=f.read_manifest(f.SOURCE/'stereo_oidn_capture_manifest.json',f.CAPTURE_SCHEMA)
capture['scenes']=[s for s in capture['scenes'] if s['scene_family']!='breakfast-room']
by_name={s['name']:s for s in capture['scenes']}
capture['samples']=[s for s in capture['samples'] if s['scene'] in by_name]
m=dict(dimensions=capture['dimensions'],reuse_modes=['off','on'],split_policy={'scene_assignment':f.ASSIGN},samples=[])
for sample in capture['samples']:
    s=by_name[sample['scene']];base=f.VNPZ if s['scene_family']=='veach-ajar' else f.PREP
    r=dict(id=sample['id'],scene=s['scene_family'],capture_scene=s['name'],seed=sample['seed'],reuse=sample['reuse'],split=s['split'],frame=s['pose_index'],reference_spp={'veach-ajar':65536,'living-room':32768}.get(s['scene_family'],sample['reference_spp']))
    for field in ('sample_archive','geometry_archive','static_archive'):r[field]={'path':str(base/'dataset/states'/s['name']/(field+'.npz'))}
    m['samples'].append(r)
f.validate_grid(m,capture);checks.append('real_144_state_576_sample_metadata_grid_passes')
bad=copy.deepcopy(m);bad['samples'][0]['split']='test';expect_failure(lambda:f.validate_grid(bad,capture),'split_leakage_blocks')
bad=copy.deepcopy(m);bad['samples'].pop();expect_failure(lambda:f.validate_grid(bad,capture),'missing_sample_blocks')
bad=copy.deepcopy(m);bad['samples'][0]['sample_archive']['path']='/data1/syq/stereo-oidn-quest3-d1-small-v1/dataset-samples-linux-v1/old.npz';expect_failure(lambda:f.validate_grid(bad,capture),'old_dataset_path_blocks')
bad=copy.deepcopy(m);next(s for s in bad['samples'] if s['scene']=='veach-ajar')['reference_spp']=16384;expect_failure(lambda:f.validate_grid(bad,capture),'stale_veach_reference_blocks')

# Verify the 2+14 reference adapter with mocked completed manifests, hashes and file records.
# These fixtures never become production outputs and never bypass the runtime prerequisites.
source=f.read_manifest(f.SOURCE/'stereo_oidn_capture_manifest.json',f.CAPTURE_SCHEMA)
old_report=f.read(f.SOURCE/'adaptive_reference_report.json')
scenes=sorted(s['name'] for s in source['scenes'] if s['scene_family']=='veach-ajar')
pilot_names={'veach-ajar-d1-p06','veach-ajar-d1-p07'};fixtures={}
for root,names in [(f.PILOT,[s for s in scenes if s in pilot_names]),(f.VEACH,[s for s in scenes if s not in pilot_names])]:
    entries=[];results=[]
    for name in names:
        branches=[]
        for branch in (0,1):
            folder=root/'supplement/prepared'/name/f'reference-{branch}'/'frame_000016'
            outputs=[dict(path=str(root/'merged/prepared'/name/f'reference-{branch}'/'frame_000016'/f'eye_{eye}_0.raw'),sha256='mock-sha') for eye in (0,1)]
            fixtures[str(folder/'complete.json')]=dict(reference_spp=65536,streams=[dict(seed=940001+branch,spp=65536)],outputs=outputs)
            branches.append(dict(branch=branch,folder=str(folder)))
        entries.append(dict(scene=name,branches=branches))
        results.append(dict(scene=name,after=dict(passed=True,reference_spp_per_seed=65536,estimated_mean_psnr_asinh=51.,p99_relative_half_difference=.01)))
    fixtures[str(root/'plan.json')]={'states':entries};fixtures[str(root/'results.json')]={'states':results}
fixtures[str(f.SOURCE/'adaptive_reference_report.json')]=old_report
def fake_read(path):return copy.deepcopy(fixtures[str(path)])
def fake_record(path):return dict(path=str(path),bytes=16,sha256='mock-sha')
with patch.object(f,'read',side_effect=fake_read),patch.object(f,'read_manifest',return_value=copy.deepcopy(source)),patch.object(f,'sha',return_value='mock-sha'),patch.object(f,'file_record',side_effect=fake_record),patch.object(f,'save') as saved:
    cap=f.build_veach_capture()
    assert len(cap['scenes'])==16 and len(cap['samples'])==64
    assert all(s['split']=='validation' and s['reference_spp_by_frame']=={'16':65536} for s in cap['scenes'])
    assert all(s['reference_spp']==65536 for s in cap['samples'])
    assert saved.call_count==1
    checks.append('two_pilot_plus_fourteen_supplement_adapter_passes')

old=f.read(f.OLD_CONFIG)['training']
for key,j in f.JOBS.items():
    config=f.read(f.TRAIN/'config'/f'formal-{j["model"]}.json')
    expected=copy.deepcopy(old);expected.update(model_id=j['model'],dataset_manifest=str(f.DATASET),output_root=str(f.TRAIN/'formal'/j['model']),gradient_accumulation_steps=1,distributed_backend='nccl')
    assert config['training']==expected
    assert config['automation']['ddp_world_size']==2 and config['automation']['resume'] is False
    assert config['automation']['gpu_uuids']==f.GPUS
    assert config['training']['batch_size']*config['training']['gradient_accumulation_steps']*2==2
    command=f.torchrun_command(key,'formal')
    assert '--nproc-per-node=2' in command and '--max-restarts=0' in command
    smoke=f.read(f.TRAIN/'config'/f'smoke-ddp-{j["model"]}.json')['training']
    assert smoke['epochs']==1 and smoke['max_steps']==2 and smoke['gradient_accumulation_steps']==1
    for section in ('training','evaluation','export'):assert 'stereo-oidn-quest3-d1-training-v1/' not in json.dumps(config[section])
checks.append('ddp_world_size_two_and_effective_batch_two_outputs_isolated')

f.save(ROOT/'selftest.json',dict(passed=True,utc=f.now(),checks=checks,count=len(checks),gpu_used=False,driver_sha256=f.sha(ROOT/'followups.py'),test_sha256=f.sha(Path(__file__)),note='Trigger/metadata tests; real GPU smoke results are from the existing preparation job. No formal training started.'))
print(json.dumps(f.read(ROOT/'selftest.json'),indent=2))
