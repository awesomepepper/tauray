"""Two one-shot dependency watchers: accepted veach NPZ, then PA/C training."""
import collections
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
PREP=Path('/data3/syq/stereo-oidn-prepare-gpu1-20260916')
VEACH=Path('/data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916')
PILOT=Path('/data3/syq/stereo-oidn-veach-reference-pilot-65536-20260916')
VNPZ=Path('/data1/syq/stereo-oidn-veach-npz-65536-20260916')
TRAIN=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916')
DATASET=TRAIN/'dataset/dataset_manifest.json'
SOURCE=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-mask-fixed-20260914/stereo_oidn_quest3_d1_small_v1')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD_CONFIG=Path('/data2/syq/stereo-oidn-quest3-d1-training-v1/config/formal-centered-trunk-h4-h2-pa-splat.json')
WEIGHTS=Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')
PY='/data2/syq/envs/stereo-oidn/bin/python'
TPY='/data2/syq/envs/stereo-oidn-train/bin/python'
GPU0='GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6'
GPU1='GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc'
GPUS=[GPU0,GPU1]
JOBS={key:dict(model=model,gpus=GPUS,physical_gpus=[0,1],world_size=2)
      for key,model in [('pa','centered-trunk-h4-h2-pa-splat'),('c','centered-trunk-h4-h2-compact-splat')]}
ASSIGN={'bathroom':'train','living-room-2':'train','modern-hall':'train','staircase':'train',
        'coffee-maker':'validation','veach-ajar':'validation','bathroom2':'test','kitchen':'test','living-room':'test'}
GIB=1024**3
POLL=300
sys.path.insert(0,str(PREP/'code'))
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                  TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),
                  TORCH_EXTENSIONS_DIR=str(ROOT/'cache/torch_extensions'),CUDA_CACHE_PATH=str(ROOT/'cache/cuda'))
from stereo_oidn.io import read_manifest,write_manifest,file_record,CAPTURE_SCHEMA,DATASET_SCHEMA
from stereo_oidn.dataset import validate_sample_records,verify_dataset_archives

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def status(task,stage,**kw):
    v=dict(utc=now(),task=task,stage=stage,**kw);save(ROOT/task/'status.json',v);print(json.dumps(v),flush=True)
def space(path,extra=0):
    free=shutil.disk_usage(path).free
    if free<35*GIB+extra:raise RuntimeError(f'{path}: free {free/GIB:.1f} GiB below reserve + working space')
def env(gpu=''):
    e=os.environ.copy()
    for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','MASTER_ADDR','MASTER_PORT'):e.pop(k,None)
    e.update(CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=str(PREP/'code'))
    return e
def unlocked(path):
    with Path(path).open('r') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    return True
def gpu_idle(gpu):
    line=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20).strip()
    u,util,mem=[x.strip() for x in line.split(',')];assert u==gpu
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    detail=dict(gpu=u,utilization=int(util),memory_mib=int(mem),compute_process_present=gpu in apps)
    return int(util)<=5 and int(mem)<256 and gpu not in apps,detail

def check_environment():
    p=read(ROOT/'plan.json')
    for name,digest in p['fixed_sha256'].items():assert sha(name)==digest,('changed input/code',name)
    previous=read(PREP/'plan.json')
    for name,digest in previous['code_sha256'].items():assert sha(PREP/name)==digest,name
    for name,digest in previous['input_sha256'].items():assert sha(name)==digest,name

def setup():
    assert not (ROOT/'plan.json').exists() and not VNPZ.exists() and not TRAIN.exists(),'Existing output; inspect before reuse'
    for d in (ROOT/'tmp',ROOT/'cache',ROOT/'veach',ROOT/'training',VNPZ,TRAIN/'config',TRAIN/'dataset',TRAIN/'logs'):d.mkdir(parents=True,exist_ok=True)
    old=read(OLD_CONFIG)
    for key,j in JOBS.items():
        c=copy.deepcopy(old);m=j['model']
        c['name']=f'mask-fixed-nine-scenes-formal-{m}'
        c['renderer_profile']=str(SOURCE.parent.parent/'regeneration-mask-20260914/renderer-formal-single-gpu.json')
        c['training'].update(model_id=m,dataset_manifest=str(DATASET),output_root=str(TRAIN/'formal'/m),gradient_accumulation_steps=1,distributed_backend='nccl')
        assert c['training']['epochs']==40 and c['training']['batch_size']==1 and c['training']['gradient_accumulation_steps']==1
        assert not c['training'].get('freeze_mono',False) and not c['training'].get('max_steps',0)
        assert not any(k in c['training'] for k in ('resume','initial_weights'))
        c['evaluation'].update(dataset_manifest=str(DATASET),output_root=str(TRAIN/'evaluation'/m),checkpoints=[dict(model_id=m,path=str(TRAIN/'formal'/m/'best.safetensors'))])
        c['export'].update(model_id=m,checkpoint=str(TRAIN/'formal'/m/'best.safetensors'),output=str(TRAIN/'export'/f'{m}.onnx'))
        c['automation']=dict(gpu_uuids=GPUS,physical_gpus=[0,1],ddp_world_size=2,sequential_models=['pa','c'],resume=False,auto_evaluation=False,auto_export=False)
        save(TRAIN/'config'/f'formal-{m}.json',c)
    inputs=[Path(__file__),ROOT/'watch-veach.sh',ROOT/'watch-training.sh',PREP/'plan.json',PREP/'prepare.py',VEACH/'plan.json',VEACH/'collect.py',PILOT/'plan.json',PILOT/'results.json',SOURCE/'stereo_oidn_capture_manifest.json',SOURCE/'adaptive_reference_report.json',OLD_CONFIG,WEIGHTS]
    inputs += list((TRAIN/'config').glob('*.json'))
    inputs += [PREP/'smoke'/j['model']/'smoke-result.json' for j in JOBS.values()]
    save(ROOT/'plan.json',dict(created_utc=now(),poll_seconds=POLL,wait_timeout_hours=72,
         fixed_sha256={str(p):sha(p) for p in inputs},jobs=JOBS,expected_states=144,expected_samples=576,
         scene_assignment=ASSIGN,veach_npz=str(VNPZ),dataset=str(DATASET),training_root=str(TRAIN),
         original_preprocessing_code=str(PREP/'code'),code_inventory_sha256=sha(PREP/'plan.json'),
         ddp_world_size=2,sequential_models=['pa','c'],global_batch_size_per_model=2,official_initialize_only=True,
         source_and_old_training_untouched=True,auto_evaluation=False,auto_export=False,
         commands={key:torchrun_command(key,'formal') for key in JOBS}))
    check_environment()
    for task in ('veach','training'):status(task,'configured')

def reference_ready():
    st=read(VEACH/'status.json')
    if st['stage']=='failed':raise RuntimeError(f'Veach reference failed: {st}')
    if st['stage']!='complete-awaiting-review':return False,dict(reference_stage=st['stage'],completed_jobs=st.get('completed_jobs'))
    r=read(VEACH/'results.json')
    assert st['completed_jobs']==28 and st['completed_states']==14
    assert r['source_unchanged'] is True and r['all_16_passed'] is True and r['passed_count']==14
    assert len(r['states'])==14 and all(s['after']['passed'] is True for s in r['states'])
    prior=read(PILOT/'results.json');assert prior['passed_count']==2 and prior['source_unchanged'] is True
    if not unlocked(VEACH/'job.lock'):return False,dict(reference_stage='finalizing')
    # Preprocessing is CPU-only, but wait until the designated producer releases GPU0.
    idle,detail=gpu_idle(GPU0)
    return idle,dict(reference_stage=st['stage'],**detail)

def build_veach_capture():
    c=read_manifest(SOURCE/'stereo_oidn_capture_manifest.json',CAPTURE_SCHEMA)
    reports={s['scene']:s for s in read(SOURCE/'adaptive_reference_report.json')['states']}
    candidates={};audit_records=[]
    for root in (PILOT,VEACH):
        results=read(root/'results.json');audits={s['scene']:s['after'] for s in results['states']}
        for s in read(root/'plan.json')['states']:
            name=s['scene'];a=audits[name]
            assert name.startswith('veach-ajar-d1-') and name not in candidates
            assert a['passed'] is True and a['reference_spp_per_seed']==65536
            assert a['estimated_mean_psnr_asinh']>=50 and a['p99_relative_half_difference']<=.02
            pairs=[];streams=[]
            for b in sorted(s['branches'],key=lambda b:b['branch']):
                marker=read(Path(b['folder'])/'complete.json')
                assert marker['reference_spp']==65536 and sum(x['spp'] for x in marker['streams'])==65536
                outputs=marker['outputs'];assert len(outputs)==2
                pair=[]
                for eye,r in enumerate(outputs):
                    f=Path(r['path'])
                    assert f==root/'merged/prepared'/name/f'reference-{b["branch"]}'/'frame_000016'/f'eye_{eye}_0.raw'
                    assert sha(f)==r['sha256'];pair.append(file_record(f))
                pairs.append(pair);streams.append(marker['streams'])
            assert len(pairs)==2 and not ({x['seed'] for x in streams[0]} & {x['seed'] for x in streams[1]})
            candidates[name]=pairs
            report=copy.deepcopy(reports[name]);report.update(passed=True,final_spp_per_seed=65536,exhausted_maximum=False)
            report['audits'].append(a)
            for b,values in zip(report['reference_branches'],streams):b['streams']=values
            audit_records.append(report)
    assert len(candidates)==16
    c['scenes']=[copy.deepcopy(s) for s in c['scenes'] if s['scene_family']=='veach-ajar']
    for s in c['scenes']:
        assert s['split']=='validation';s['references_by_frame']={'16':candidates[s['name']]};s['reference_spp_by_frame']={'16':65536}
    c['samples']=[copy.deepcopy(s) for s in c['samples'] if s['scene'] in candidates]
    assert len(c['scenes'])==16 and len(c['samples'])==64
    for s in c['samples']:s['reference_spp']=65536
    # All actual capture file records are absolute; stop rather than reinterpret relative data.
    def absolute_records(x):
        if isinstance(x,dict):
            if 'path' in x and 'sha256' in x and not Path(x['path']).is_absolute():x['path']=str((SOURCE/x['path']).resolve())
            for v in x.values():absolute_records(v)
        elif isinstance(x,list):
            for v in x:absolute_records(v)
    absolute_records(c)
    save(VNPZ/'reference-acceptance.json',dict(all_passed=True,states=audit_records,source_capture_sha256=sha(SOURCE/'stereo_oidn_capture_manifest.json')))
    c['adaptive_reference_report']=file_record(VNPZ/'reference-acceptance.json')
    c['reference_policy']=dict(c['reference_policy'],levels=[4096,8192,16384,32768,65536])
    c['preparation_scope']=dict(partial=True,family='veach-ajar',split='validation',reference_spp_per_branch=65536)
    return c

def veach_preprocess():
    check_environment();space(VNPZ,5*GIB)
    assert not (VNPZ/'selected-capture.json').exists(),'Do not overwrite a previously triggered job'
    capture=build_veach_capture();write_manifest(VNPZ/'selected-capture.json',capture)
    spec=importlib.util.spec_from_file_location('existing_preparation_helper',PREP/'prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    # Reuse verified conversion/roundtrip code in this process only. Never edit its source.
    helper.ROOT=VNPZ;helper.check_frozen=check_environment
    helper.space=lambda extra=0:space(VNPZ,extra)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    (VNPZ/'tmp').mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(VNPZ/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'))
    manifests=[]
    for i,s in enumerate(sorted(capture['scenes'],key=lambda s:s['name'])):
        status('veach','preprocessing',scene=s['name'],completed_states=i,total_states=16)
        manifests.append(helper.preprocess_one(capture,s))
        save(VNPZ/'progress.json',dict(completed_states=i+1,total_states=16,last_state=s['name']))
    path=VNPZ/'dataset/dataset_manifest.json';helper.combine(manifests,path)
    m=read_manifest(path,DATASET_SCHEMA)
    m['preparation_scope']=dict(partial=True,family='veach-ajar',split='validation',veach_validation_pending=False)
    write_manifest(path,m)
    report=verify_dataset_archives(path);assert report['samples']==64
    assert all(s['scene']=='veach-ajar' and s['split']=='validation' and s['reference_spp']==65536 for s in m['samples'])
    check_environment()
    result=dict(passed=True,completed_utc=now(),completed_states=16,samples=64,dataset=str(path),dataset_record=file_record(path),verification=report,finite=True,lossless_roundtrip=True,source_unchanged=True)
    save(VNPZ/'results.json',result);save(ROOT/'veach/results.json',result)
    status('veach','complete',completed_states=16,samples=64,dataset=str(path))

def preprocessing_ready():
    a=read(PREP/'status.json');b=read(ROOT/'veach/status.json')
    for name,s in [('main128',a),('veach16',b)]:
        if s['stage']=='failed':raise RuntimeError(f'{name} prerequisite failed: {s}')
    detail=dict(main_stage=a['stage'],main_states=a.get('completed_states'),veach_stage=b['stage'],veach_states=b.get('completed_states'))
    if a['stage']!='complete-awaiting-review' or b['stage']!='complete':return False,detail
    ar=read(PREP/'results.json');br=read(VNPZ/'results.json')
    assert ar['passed'] is True and ar['originals_unchanged'] is True and ar['verification']['samples']==512
    assert br['passed'] is True and br['source_unchanged'] is True and br['completed_states']==16 and br['samples']==64
    assert all(ar['smoke'][j['model']]['passed'] is True for j in JOBS.values())
    if not unlocked(PREP/'watch.lock') or not unlocked(ROOT/'veach/watch.lock'):return False,dict(detail,finalizing=True)
    return True,detail

def validate_grid(m,capture):
    assert m['dimensions']==dict(width=1680,height=1760)
    assert set(m['reuse_modes'])=={'on','off'} and len(m['samples'])==576
    validate_sample_records(m['samples'],required_reuse_modes=m['reuse_modes'])
    assert m['split_policy']['scene_assignment']==ASSIGN
    assert collections.Counter(s['split'] for s in m['samples'])=={'train':256,'validation':128,'test':192}
    states=collections.defaultdict(list)
    for s in m['samples']:
        assert ASSIGN[s['scene']]==s['split'];states[s['capture_scene']].append(s)
        expected_spp={'living-room':32768,'veach-ajar':65536}.get(s['scene'])
        if expected_spp:assert s['reference_spp']==expected_spp
        for field in ('sample_archive','geometry_archive','static_archive'):
            p=Path(s[field]['path']);assert p.is_absolute()
            assert any(p.is_relative_to(r/'dataset/states') for r in (PREP,VNPZ)),('foreign archive',p)
    assert len(states)==144
    for name,rows in states.items():
        assert len(rows)==4 and len({r['seed'] for r in rows})==2
        assert len({(r['seed'],r['reuse']) for r in rows})==4
        assert len({r['frame'] for r in rows})==1
    assert collections.Counter(s['scene_family'] for s in capture['scenes'])=={f:16 for f in ASSIGN}
    assert {s['name'] for s in capture['scenes']}==set(states)
    assert {s['id'] for s in capture['samples']}=={s['id'] for s in m['samples']}
    assert len(capture['samples'])==576 and len(capture['scenes'])==144

def assemble_and_verify():
    check_environment();space(TRAIN,5*GIB);assert not DATASET.exists()
    roots=(PREP,VNPZ);parts=[read_manifest(r/'dataset/dataset_manifest.json',DATASET_SCHEMA) for r in roots]
    captures=[read_manifest(r/'selected-capture.json',CAPTURE_SCHEMA) for r in roots]
    acceptance=[read(r/'reference-acceptance.json') for r in roots]
    assert all(a['all_passed'] is True for a in acceptance)
    audits=[s for a in acceptance for s in a['states']];assert len(audits)==144
    assert len({s['scene'] for s in audits})==144
    for s in audits:
        a=s['audits'][-1];assert s['passed'] is True and a['passed'] is True
        assert a['estimated_mean_psnr_asinh']>=50 and a['p99_relative_half_difference']<=.02
    # Every state must have completed roundtrip/finite/archive verification, not just a file on disk.
    for root,cap in zip(roots,captures):
        for s in cap['scenes']:
            report=read(root/'dataset/states'/s['name']/'verification.json')
            assert report['status']=='pass' and report['samples']==4 and report['finite'] is True and report['lossless_roundtrip'] is True
    acceptance_path=TRAIN/'dataset/reference-acceptance.json'
    save(acceptance_path,dict(all_passed=True,states=audits,source_reports=[file_record(r/'reference-acceptance.json') for r in roots]))
    capture=copy.deepcopy(captures[0]);capture['scenes']=[s for c in captures for s in c['scenes']];capture['samples']=[s for c in captures for s in c['samples']]
    capture['adaptive_reference_report']=file_record(acceptance_path)
    capture['reference_policy']=dict(capture['reference_policy'],levels=[4096,8192,16384,32768,65536])
    capture['preparation_scope']=dict(partial=False,excluded_families=['breakfast-room'],source_parts=[file_record(r/'selected-capture.json') for r in roots])
    capture_path=TRAIN/'dataset/capture_manifest.json';write_manifest(capture_path,capture)
    m=copy.deepcopy(parts[0]);m['samples']=[s for p in parts for s in p['samples']]
    m['capture_manifest']=file_record(capture_path);m['adaptive_reference_report']=file_record(acceptance_path);m['reference_policy']=capture['reference_policy']
    for k in ('scene_assignment','capture_scene_assignment'):
        m['split_policy'][k]={a:b for p in parts for a,b in p['split_policy'][k].items()}
    m['geometry_coverage']={a:b for p in parts for a,b in p['geometry_coverage'].items()}
    exact=m['geometry_contract']['exact_center_available'];exact['per_scene']={a:b for p in parts for a,b in p['geometry_contract']['exact_center_available']['per_scene'].items()};exact['all']=all(exact['per_scene'].values())
    m['preparation_scope']=dict(partial=False,veach_validation_pending=False,breakfast_excluded=True,formal_training_authorized=True,source_datasets=[file_record(r/'dataset/dataset_manifest.json') for r in roots])
    validate_grid(m,capture)
    staging=TRAIN/'dataset/dataset_manifest.pending.json';write_manifest(staging,m)
    status('training','verifying-full-dataset',states=144,samples=576)
    report=verify_dataset_archives(staging);assert report['samples']==576 and report['unique_archives']==864
    # Authentication above covers all splits including test; only train/validation are optimized/scored.
    os.replace(staging,DATASET)
    report['manifest']=str(DATASET)
    save(TRAIN/'dataset/READY.json',dict(passed=True,utc=now(),dataset_record=file_record(DATASET),verification=report,quality_passed_states=144,states=144,samples=576,scene_assignment=ASSIGN,code_plan=file_record(PREP/'plan.json')))

def wait_for(task,fn):
    deadline=time.monotonic()+72*3600
    while True:
        ready,detail=fn();status(task,'waiting',ready=ready,**detail)
        if ready:
            time.sleep(30)
            ready,detail=fn()
            if ready:return
        if time.monotonic()>deadline:raise TimeoutError('72h prerequisite wait exceeded')
        time.sleep(POLL)

def torchrun_command(key,phase):
    return [TPY,'-B','-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=2','--max-restarts=0',str(Path(__file__)),'train-ddp',key,phase]

def configure_ddp():
    """Explicit user-requested revision before either watcher has been started."""
    assert not (ROOT/'training/LAUNCHED.json').exists()
    assert all(read(ROOT/task/'status.json')['stage']=='configured' for task in ('veach','training'))
    assert not (TRAIN/'formal').exists() and not (TRAIN/'smoke-ddp').exists()
    backup=ROOT/'before-ddp';backup.mkdir()
    shutil.copy2(ROOT/'plan.json',backup/'plan.json')
    for key,j in JOBS.items():
        path=TRAIN/'config'/f'formal-{j["model"]}.json';shutil.copy2(path,backup/path.name)
        config=read(path)
        config['training'].update(gradient_accumulation_steps=1,distributed_backend='nccl')
        config['automation']=dict(gpu_uuids=GPUS,physical_gpus=[0,1],ddp_world_size=2,sequential_models=['pa','c'],resume=False,auto_evaluation=False,auto_export=False)
        save(path,config)
        smoke=dict(schema=config['schema'],name=f'ddp-smoke-{j["model"]}',training=copy.deepcopy(config['training']))
        smoke['training'].update(dataset_manifest=str(TRAIN/'dataset/ddp-smoke-manifest.json'),output_root=str(TRAIN/'smoke-ddp'/j['model']),epochs=1,max_steps=2,workers=0)
        save(TRAIN/'config'/f'smoke-ddp-{j["model"]}.json',smoke)
    p=read(ROOT/'plan.json');p.pop('single_gpu_per_model',None)
    p.update(jobs=JOBS,ddp_world_size=2,sequential_models=['pa','c'],ddp_smoke_required_before_formal=True,
             commands={key:torchrun_command(key,'formal') for key in JOBS},smoke_commands={key:torchrun_command(key,'smoke') for key in JOBS},ddp_revision_utc=now())
    tracked=[Path(__file__),ROOT/'test_followups.py',ROOT/'test_merge.py']+list((TRAIN/'config').glob('*.json'))
    for path in tracked:p['fixed_sha256'][str(path)]=sha(path)
    save(ROOT/'plan.json',p);check_environment()

def make_ddp_smoke_manifest():
    m=read_manifest(DATASET,DATASET_SCHEMA)
    m['samples']=[s for s in m['samples'] if s['capture_scene'] in ('bathroom-d1-p00','coffee-maker-d1-p00')]
    assert len(m['samples'])==8 and collections.Counter(s['split'] for s in m['samples'])=={'train':4,'validation':4}
    m['smoke_source_dataset']=file_record(DATASET)
    m['preparation_scope']=dict(smoke_only=True,formal_training_authorized=False,ddp_world_size=2)
    validate_sample_records(m['samples'],required_reuse_modes=m['reuse_modes'])
    write_manifest(TRAIN/'dataset/ddp-smoke-manifest.json',m)

def train_one(key,phase):
    import torch
    import stereo_oidn.train as training
    from stereo_oidn.io import load_checkpoint
    j=JOBS[key];model=j['model'];smoke=phase=='smoke';task=key+'-smoke' if smoke else key
    rank=int(os.environ['RANK']);local_rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==2 and rank==local_rank and rank in (0,1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(GPUS) and torch.cuda.device_count()==2
    torch.cuda.set_device(local_rank)
    output=TRAIN/('smoke-ddp' if smoke else 'formal')/model
    # Parent reserves an empty output before torchrun; ranks may race past mkdir,
    # so duplicate-run protection is enforced by the parent and per-rank locks.
    config_path=TRAIN/'config'/f'{"smoke-ddp" if smoke else "formal"}-{model}.json'
    assert Path(training.__file__).resolve().is_relative_to(PREP/'code')
    check_environment();ready=read(TRAIN/'dataset/READY.json')
    assert ready['passed'] is True and sha(DATASET)==ready['dataset_record']['sha256']
    if smoke:
        m=read_manifest(TRAIN/'dataset/ddp-smoke-manifest.json',DATASET_SCHEMA)
        assert m['smoke_source_dataset']['sha256']==ready['dataset_record']['sha256'] and len(m['samples'])==8
    updates=0;first_changed=None;original_step=torch.optim.AdamW.step;original_loss=training._loss_components
    def guarded_loss(*a,**kw):
        result=original_loss(*a,**kw)
        assert all(torch.isfinite(v).all().item() for v in result[1].values()),'Non-finite loss'
        return result
    def guarded_step(opt,*a,**kw):
        nonlocal updates,first_changed
        params=[p for g in opt.param_groups for p in g['params'] if p.grad is not None]
        assert params and torch.stack([torch.isfinite(p.grad).all() for p in params]).all().item(),'Non-finite gradient'
        before=[p.detach().clone() for p in params] if updates==0 else None
        result=original_step(opt,*a,**kw)
        assert torch.stack([torch.isfinite(p).all() for p in params]).all().item(),'Non-finite weights'
        if before is not None:
            first_changed=sum(not torch.equal(p.detach(),b) for p,b in zip(params,before));assert first_changed>0
        updates+=1
        if rank==0 and (updates==1 or updates%10==0):status(task,'training',model=model,optimizer_updates_per_rank=updates,physical_gpus=[0,1],world_size=2)
        return result
    original_checkpoint=training.save_checkpoint;checkpoint_writes=[]
    def primary_checkpoint(*a,**kw):
        assert rank==0,'Nonprimary rank attempted checkpoint write'
        checkpoint_writes.append(str(a[0]));return original_checkpoint(*a,**kw)
    torch.optim.AdamW.step=guarded_step;training._loss_components=guarded_loss
    training.save_checkpoint=primary_checkpoint
    save(ROOT/task/f'rank-{rank}-start.json',dict(utc=now(),pid=os.getpid(),rank=rank,local_rank=local_rank,physical_gpu=local_rank,python=sys.executable,torch=torch.__version__,gpus=GPUS,imported_train=training.__file__,config=file_record(config_path),dataset=file_record(DATASET),resume=False))
    try:training.train_model(config_path,device='cuda',repo=REPO)
    finally:
        torch.optim.AdamW.step=original_step;training._loss_components=original_loss;training.save_checkpoint=original_checkpoint
    expected_epochs=1 if smoke else 40;expected_updates=2 if smoke else 5120
    manifest=read(output/'train_manifest.json');assert len(manifest['history'])==expected_epochs and updates==expected_updates
    assert manifest['distributed']['world_size']==2 and manifest['distributed']['global_batch_size']==2
    assert manifest['distributed']['checkpoint_writer_rank']==0 and manifest['distributed']['gradient_accumulation_steps']==1
    assert bool(checkpoint_writes)==(rank==0)
    for row in manifest['history']:
        assert all(math.isfinite(v) for k in ('train','validation') for v in row[k].values())
    tensors,metadata=load_checkpoint(output/'best.safetensors')
    assert all(torch.isfinite(v).all().item() for v in tensors.values())
    assert metadata['initialization']['source']['registry_id']=='oidn-2.5.1-rt-hdr-calb-cnrm-balanced'
    result=dict(passed=True,completed_utc=now(),phase=phase,rank=rank,epochs=expected_epochs,optimizer_updates_per_rank=updates,first_updated_parameters=first_changed,checkpoint_write_count=len(checkpoint_writes),best_checkpoint=file_record(output/'best.safetensors'),train_manifest=file_record(output/'train_manifest.json'),gpus=GPUS,world_size=2,global_batch_size=2)
    save(ROOT/task/f'rank-{rank}-results.json',result)

def both_idle():
    values=[gpu_idle(gpu) for gpu in GPUS]
    return all(v[0] for v in values),{f'gpu{index}':v[1] for index,v in enumerate(values)}

def run_ddp(key,phase):
    j=JOBS[key];smoke=phase=='smoke';task=key+'-smoke' if smoke else key
    output=TRAIN/('smoke-ddp' if smoke else 'formal')/j['model']
    assert not output.exists(),'Refusing to overwrite model outputs'
    assert both_idle()[0],'Both GPUs must be idle before torchrun'
    command=torchrun_command(key,phase)
    save(ROOT/task/'command.json',dict(argv=command,cwd=str(ROOT),gpus=GPUS,pythonpath=str(PREP/'code'),world_size=2))
    limit=1800 if smoke else 7*24*3600
    log_path=TRAIN/'logs'/f'{"smoke-ddp-" if smoke else ""}{j["model"]}.log'
    with log_path.open('x') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env(','.join(GPUS)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic()
        try:
            while child.poll() is None:
                space(TRAIN,2*GIB)
                if time.monotonic()-start>limit:raise TimeoutError(f'{task} exceeded timeout')
                status('training','ddp-smoke' if smoke else 'running',model=j['model'],launcher_pid=child.pid,physical_gpus=[0,1],world_size=2)
                time.sleep(10 if smoke else 60)
            assert child.returncode==0,f'{task} failed; see {log_path}'
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
    ranks=[read(ROOT/task/f'rank-{rank}-results.json') for rank in (0,1)]
    assert all(r['passed'] is True and r['world_size']==2 and r['global_batch_size']==2 for r in ranks)
    assert ranks[0]['checkpoint_write_count']>0 and ranks[1]['checkpoint_write_count']==0
    assert ranks[0]['best_checkpoint']['sha256']==ranks[1]['best_checkpoint']['sha256']
    result=dict(passed=True,completed_utc=now(),phase=phase,model=j['model'],world_size=2,global_batch_size=2,ranks=ranks)
    save(ROOT/task/'results.json',result);status(task,'complete',phase=phase,world_size=2)

def launch_training():
    check_environment();assert preprocessing_ready()[0]
    assemble_and_verify()
    wait_for('training',both_idle);check_environment()
    assert all(not (TRAIN/'formal'/j['model']).exists() for j in JOBS.values())
    make_ddp_smoke_manifest()
    # Both architectures must pass real two-rank initialization/forward/backward/
    # updates and primary-only checkpoint checks before ANY formal training.
    for key in JOBS:
        wait_for('training',both_idle);run_ddp(key,'smoke')
    assert all(read(ROOT/(key+'-smoke')/'results.json')['passed'] is True for key in JOBS)
    # Exclusive durable marker prevents any automatic duplicate/resume launch.
    with (ROOT/'training/LAUNCHED.json').open('x') as f:json.dump(dict(utc=now(),jobs=JOBS,dataset=file_record(DATASET)),f)
    for key in JOBS:
        wait_for('training',both_idle);run_ddp(key,'formal')
    assert all(read(ROOT/key/'results.json')['passed'] is True for key in JOBS)
    save(ROOT/'training/results.json',dict(passed=True,completed_utc=now(),models={key:read(ROOT/key/'results.json') for key in JOBS}))
    status('training','complete',models=list(JOBS),world_size=2)

def main():
    mode=sys.argv[1]
    if mode=='setup':setup();return
    if mode=='configure-ddp':configure_ddp();return
    child=mode=='train-ddp'
    key=sys.argv[2] if child else None;phase=sys.argv[3] if child else None
    if child:assert key in JOBS and phase in ('smoke','formal')
    task=(key+'-smoke' if phase=='smoke' else key) if child else {'watch-veach':'veach','watch-training':'training'}[mode]
    (ROOT/task).mkdir(exist_ok=True)
    def interrupted(*_):raise KeyboardInterrupt('Task interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    lock_name=f'rank-{os.environ["RANK"]}.lock' if child else 'watch.lock'
    with (ROOT/task/lock_name).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if child:train_one(key,phase)
            else:
                check_environment()
                assert not (ROOT/task/'results.json').exists(),'Already completed; no automatic rerun'
                if mode=='watch-veach':wait_for(task,reference_ready);veach_preprocess()
                else:wait_for(task,preprocessing_ready);launch_training()
        except BaseException as error:
            fail_task=task+'/rank-'+os.environ['RANK'] if child else task
            status(fail_task,'failed',error=repr(error),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
