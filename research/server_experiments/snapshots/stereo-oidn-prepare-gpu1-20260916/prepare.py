"""One-shot, fail-closed preparation. No formal training or source mutations."""
import copy
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
REPO = Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
SOURCE = Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-mask-fixed-20260914/stereo_oidn_quest3_d1_small_v1')
LIVING = Path('/data3/syq/stereo-oidn-living-reference-32768-gpu1-20260916')
PILOT = Path('/data3/syq/stereo-oidn-reference-pilot-mask-20260916')
OLD_CONFIG = Path('/data2/syq/stereo-oidn-quest3-d1-training-v1/config/formal-centered-trunk-h4-h2-pa-splat.json')
WEIGHTS = Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')
PYTHON = '/data2/syq/envs/stereo-oidn/bin/python'
TRAIN_PYTHON = '/data2/syq/envs/stereo-oidn-train/bin/python'
GPU = 'GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc'
MODELS = ('centered-trunk-h4-h2-pa-splat', 'centered-trunk-h4-h2-compact-splat')
GIB = 1024**3
INTERVAL = 300
sys.path.insert(0, str(ROOT/'code'))
os.environ.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
                  TMPDIR=str(ROOT/'tmp'), XDG_CACHE_HOME=str(ROOT/'cache'), CUDA_VISIBLE_DEVICES=GPU)

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8<<20), b''): h.update(b)
    return h.hexdigest()
def save(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    t.replace(p)
def status(stage, **kw):
    v = dict(stage=stage, utc=now(), physical_gpu=1, formal_training=False, **kw)
    save(ROOT/'status.json', v); print(json.dumps(v), flush=True)
def space(extra=0):
    free = shutil.disk_usage(ROOT).free
    if free < 35*GIB + extra: raise RuntimeError(f'Insufficient data3 space: {free/GIB:.1f} GiB; 35 GiB reserve + {extra/GIB:.1f} GiB needed')
def files():
    return [p for p in (ROOT/'code').rglob('*') if p.is_file()]
def check_frozen():
    p = read(ROOT/'plan.json')
    for name, digest in p['code_sha256'].items(): assert sha(ROOT/name) == digest, name
    for name, digest in p['input_sha256'].items(): assert sha(name) == digest, name

def setup():
    assert not (ROOT/'plan.json').exists(), 'Plan already exists; do not overwrite'
    for name in ('tmp', 'cache', 'logs', 'config'): (ROOT/name).mkdir(exist_ok=True)
    shutil.copytree(REPO/'research/stereo_oidn', ROOT/'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
    # All later imports use this isolated snapshot, not a mutable editable install.
    plan = dict(created_utc=now(), poll_seconds=INTERVAL, gpu_uuid=GPU,
                prerequisite=str(LIVING), states=128, samples=512,
                excluded_families=['breakfast-room', 'veach-ajar'],
                split_policy='unchanged; preparation subset only; veach-ajar validation pending',
                compression='lossless numpy.savez_compressed; byte-for-byte array roundtrip checked',
                reserve_gib=35, formal_training=False, official_weights=str(WEIGHTS),
                models=list(MODELS), python=PYTHON, training_python=TRAIN_PYTHON,
                git_head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip(),
                git_status=subprocess.check_output(['git','-C',str(REPO),'status','--short'], text=True),
                code_sha256={str(p.relative_to(ROOT)):sha(p) for p in files()+[Path(__file__),ROOT/'launch.sh']},
                input_sha256={str(p):sha(p) for p in [SOURCE/'stereo_oidn_capture_manifest.json', SOURCE/'adaptive_reference_report.json', OLD_CONFIG, WEIGHTS, LIVING/'plan.json', PILOT/'plan.json', PILOT/'results.json']})
    save(ROOT/'plan.json', plan)
    status('configured')

def gpu_idle():
    line = subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20).strip()
    u, util, mem = [x.strip() for x in line.split(',')]
    assert u == GPU
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    idle = int(util) <= 5 and int(mem) < 256 and GPU not in apps
    return idle, dict(utilization=int(util),memory_mib=int(mem),compute_process_present=GPU in apps)

def prerequisite():
    st = read(LIVING/'status.json')
    if st['stage'] == 'failed': raise RuntimeError(f'Living reference failed: {st}')
    if st['stage'] != 'complete-awaiting-review': return False, dict(reference_stage=st['stage'], completed_jobs=st.get('completed_jobs'))
    results = read(LIVING/'results.json')
    assert st['completed_jobs']==28 and st['completed_states']==14
    assert results['source_unchanged'] is True and results['all_16_passed'] is True
    assert results['passed_count']==14 and len(results['states'])==14
    assert all(s['after']['passed'] is True for s in results['states'])
    with (LIVING/'job.lock').open('r') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return False, dict(reference_stage='finalizing')
    idle, info = gpu_idle()
    return idle, dict(reference_stage=st['stage'], **info)

def selected_capture():
    from stereo_oidn.io import read_manifest, CAPTURE_SCHEMA, file_record
    capture = read_manifest(SOURCE/'stereo_oidn_capture_manifest.json', CAPTURE_SCHEMA)
    reports = {s['scene']:s for s in read(SOURCE/'adaptive_reference_report.json')['states']}
    candidates = {}
    for root in (PILOT,LIVING):
        plan=read(root/'plan.json'); results=read(root/'results.json')
        audits={s['scene']:s['after'] for s in results['states'] if s['scene'].startswith('living-room-d1-')}
        for s in plan['states']:
            if s['scene'] not in audits: continue
            assert audits[s['scene']]['passed'] is True
            refs=[]; streams=[]
            for b in sorted(s['branches'], key=lambda x:x['branch']):
                folder=Path(b.get('folder',b.get('directory')))
                marker=read(folder/'complete.json'); assert marker['reference_spp']==32768
                pair=[]
                for rec in marker['outputs']:
                    assert sha(rec['path'])==rec['sha256']
                    pair.append(file_record(rec['path']))
                assert len(pair)==2
                assert sum(v['spp'] for v in marker['streams'])==32768
                refs.append(pair); streams.append(marker['streams'])
            assert len(refs)==2
            candidates[s['scene']] = dict(references=refs,audit=audits[s['scene']],streams=streams)
    assert len(candidates)==16
    selected=[]; accepted=[]
    for s in capture['scenes']:
        if s['scene_family'] in ('breakfast-room','veach-ajar'): continue
        s=copy.deepcopy(s); name=s['name']; report=copy.deepcopy(reports[name])
        if s['scene_family']=='living-room':
            c=candidates[name]; s['references_by_frame']={'16':c['references']}; s['reference_spp_by_frame']={'16':32768}
            report.update(passed=True,exhausted_maximum=False,final_spp_per_seed=32768)
            report['audits'].append(c['audit'])
            for b, streams in zip(report['reference_branches'],c['streams']): b['streams']=streams
        assert report['passed'] is True and report['audits'][-1]['passed'] is True
        assert report['audits'][-1]['estimated_mean_psnr_asinh'] >= 50
        assert report['audits'][-1]['p99_relative_half_difference'] <= .02
        selected.append(s); accepted.append(report)
    assert len(selected)==128
    capture['scenes']=selected; names={s['name'] for s in selected}
    capture['samples']=[copy.deepcopy(s) for s in capture['samples'] if s['scene'] in names]
    assert len(capture['samples'])==512
    by_name={s['name']:s for s in selected}
    for s in capture['samples']: s['reference_spp']=by_name[s['scene']]['reference_spp_by_frame'][str(s['frame'])]
    # File records must remain valid after the derivative manifest is relocated.
    def absolute_records(x):
        if isinstance(x,dict):
            if 'path' in x and 'sha256' in x and not Path(x['path']).is_absolute(): x['path']=str((SOURCE/x['path']).resolve())
            for v in x.values(): absolute_records(v)
        elif isinstance(x,list):
            for v in x: absolute_records(v)
    absolute_records(capture)
    save(ROOT/'reference-acceptance.json', dict(states=accepted, all_passed=True, original_capture_sha256=sha(SOURCE/'stereo_oidn_capture_manifest.json')))
    capture['adaptive_reference_report']=file_record(ROOT/'reference-acceptance.json')
    capture['preparation_scope']=dict(partial=True,excluded=['breakfast-room','veach-ajar'],original_untouched=True)
    capture['reference_policy']=dict(capture['reference_policy'], levels=[4096,8192,16384,32768],decision_source='accepted independent reference audits; living 32768 supplement')
    return capture

def compressed_writer(path, arrays):
    import numpy as np
    path=Path(path); assert path.is_relative_to(ROOT) and not path.exists()
    required=sum(x.nbytes for x in arrays.values())
    space(required+2*GIB)
    for key,value in arrays.items():
        if np.issubdtype(value.dtype,np.floating): assert np.isfinite(value).all(), (path,key)
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as f: np.savez_compressed(f,**arrays)
    with np.load(tmp,allow_pickle=False) as loaded:
        assert set(loaded.files)==set(arrays)
        for key,value in arrays.items():
            actual=loaded[key]
            assert actual.dtype==value.dtype and actual.shape==value.shape
            assert actual.tobytes()==value.tobytes(), (path,key)
    os.replace(tmp,path)

def preprocess_one(capture, scene):
    import numpy as np
    from stereo_oidn import preprocess as pp
    from stereo_oidn.io import write_manifest
    from stereo_oidn.dataset import verify_dataset_archives
    check_frozen(); space(4*GIB)
    name=scene['name']; start=time.monotonic()
    st=copy.deepcopy(capture); st['scenes']=[scene]; st['samples']=[s for s in capture['samples'] if s['scene']==name]
    assert len(st['samples'])==4
    # Validate raw references before conversion; conversion must not hide bad data.
    for pair in scene['references_by_frame']['16']:
        for rec in pair:
            a=pp.read_raw_rgba(rec['path'],1680,1760)
            assert np.isfinite(a).all() and (a[:3]>=0).all()
    source=ROOT/'captures'/f'{name}.json'; write_manifest(source,st)
    pp._atomic_npz=compressed_writer  # Only this process; no repository edits.
    path=pp.preprocess_capture(source, ROOT/'dataset'/'states'/name, verify_hashes=True, repo=REPO)
    report=verify_dataset_archives(path)
    m=read(path); assert report['samples']==4
    total=sum(p.stat().st_size for p in path.parent.rglob('*.npz'))
    save(path.parent/'verification.json',dict(**report,finite=True,lossless_roundtrip=True,seconds=time.monotonic()-start,npz_bytes=total))
    for s in m['samples']:
        for field in ('sample_archive','static_archive','geometry_archive'):
            s[field]['path']=str((path.parent/s[field]['path']).resolve())
    return m

def combine(manifests, path, *, smoke=False):
    from stereo_oidn.io import write_manifest, file_record
    from stereo_oidn.dataset import validate_sample_records
    m=copy.deepcopy(manifests[0]); m['capture_manifest']=file_record(ROOT/'selected-capture.json')
    m['samples']=[s for item in manifests for s in item['samples'] if not smoke or s['reuse']=='on']
    m['reuse_modes']=['on'] if smoke else ['off','on']
    for key in ('scene_assignment','capture_scene_assignment'):
        m['split_policy'][key]={k:v for item in manifests for k,v in item['split_policy'][key].items()}
    m['geometry_coverage']={k:v for item in manifests for k,v in item['geometry_coverage'].items()}
    exact=m['geometry_contract']['exact_center_available']
    exact['per_scene']={k:v for item in manifests for k,v in item['geometry_contract']['exact_center_available']['per_scene'].items()}; exact['all']=all(exact['per_scene'].values())
    m['preparation_scope']=dict(partial=True,veach_validation_pending=True,breakfast_excluded=True,formal_training_authorized=False,smoke_only=smoke)
    validate_sample_records(m['samples'],required_reuse_modes=m['reuse_modes'])
    write_manifest(path,m)

def run_child(command, logfile, timeout=1800):
    save(logfile.with_suffix('.command.json'),command)
    with logfile.open('w') as log:
        proc=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        begin=time.monotonic()
        try:
            while proc.poll() is None:
                space(2*GIB)
                if time.monotonic()-begin > timeout: raise TimeoutError(f'Child timeout: {command}')
                time.sleep(5)
            assert proc.returncode==0, f'Child failed ({proc.returncode}); see {logfile}'
        except BaseException:
            import signal
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise

def smoke_model(model):
    import math
    import torch
    import stereo_oidn.train as train
    from stereo_oidn.io import load_checkpoint
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU and torch.cuda.device_count()==1
    assert Path(train.__file__).resolve().is_relative_to(ROOT/'code')
    check_frozen()
    config=ROOT/'config'/f'smoke-{model}.json'
    updates=[]; original=torch.optim.AdamW.step
    def checked_step(optimizer,*args,**kwargs):
        parameters=[p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        assert parameters and all(torch.isfinite(p.grad).all().item() for p in parameters)
        before=[p.detach().clone() for p in parameters]
        out=original(optimizer,*args,**kwargs)
        assert all(torch.isfinite(p).all().item() for p in parameters)
        changed=sum(not torch.equal(p.detach(),b) for p,b in zip(parameters,before))
        assert changed>0; updates.append(dict(changed_parameters=changed,gradients_finite=True,parameters_finite=True))
        return out
    torch.optim.AdamW.step=checked_step
    try: train.train_model(config,device='cuda:0',repo=REPO)
    finally: torch.optim.AdamW.step=original
    output=ROOT/'smoke'/model; manifest=read(output/'train_manifest.json')
    assert len(updates)==1
    for row in manifest['history']:
        assert all(math.isfinite(v) for phase in ('train','validation') for v in row[phase].values())
    tensors, metadata=load_checkpoint(output/'last.safetensors')
    assert all(torch.isfinite(v).all().item() for v in tensors.values())
    assert metadata['initialization']['source']['registry_id']=='oidn-2.5.1-rt-hdr-calb-cnrm-balanced'
    save(output/'smoke-result.json',dict(passed=True,updates=updates,python=sys.executable,torch=torch.__version__,gpu_uuid=GPU,gpu_name=torch.cuda.get_device_name(0),imported_train=train.__file__,initialization=metadata['initialization'],checkpoint_sha256=sha(output/'last.safetensors')))

def execute():
    from stereo_oidn.io import write_manifest
    from stereo_oidn.dataset import verify_dataset_archives
    check_frozen(); capture=selected_capture(); write_manifest(ROOT/'selected-capture.json',capture)
    by_name={s['name']:s for s in capture['scenes']}
    first=['bathroom-d1-p00','coffee-maker-d1-p00']
    order=first+sorted(set(by_name)-set(first)); manifests=[]
    for index,name in enumerate(order):
        status('preprocessing',state=name,completed_states=index,total_states=128)
        manifests.append(preprocess_one(capture,by_name[name]))
        save(ROOT/'progress.json',dict(completed_states=index+1,total_states=128,last_state=name))
        if index==1:
            path=ROOT/'smoke-dataset-manifest.json'; combine(manifests,path,smoke=True)
            for model in MODELS:
                idle, info=gpu_idle()
                if not idle: raise RuntimeError(f'GPU1 occupied before smoke: {info}')
                t=copy.deepcopy(read(OLD_CONFIG)['training'])
                t.update(model_id=model,dataset_manifest=str(path),output_root=str(ROOT/'smoke'/model),epochs=1,max_steps=2,workers=0,batch_size=1,gradient_accumulation_steps=2)
                for key in ('resume','initial_weights'): t.pop(key,None)
                save(ROOT/'config'/f'smoke-{model}.json',dict(schema='tauray.stereo-oidn.pipeline-profile.v1',name=f'gpu1-preparation-smoke-{model}',training=t))
                status('smoke',model=model,completed_states=2)
                run_child([TRAIN_PYTHON,'-B','-u',str(Path(__file__)),'smoke',model],ROOT/'logs'/f'{model}.log')
                time.sleep(5)
    path=ROOT/'dataset'/'dataset_manifest.json'; combine(manifests,path)
    status('final-verification',completed_states=128)
    report=verify_dataset_archives(path)
    assert report['samples']==512
    check_frozen()
    save(ROOT/'results.json',dict(passed=True,completed_utc=now(),dataset=str(path),verification=report,smoke={m:read(ROOT/'smoke'/m/'smoke-result.json') for m in MODELS},formal_training=False,originals_unchanged=True,pending_scene='veach-ajar',excluded_scene='breakfast-room'))
    status('complete-awaiting-review',completed_states=128,samples=512,dataset=str(path))

def watch():
    check_frozen(); deadline=time.monotonic()+24*3600
    while True:
        ready, info=prerequisite(); status('waiting-for-reference-and-gpu1',ready=ready,**info)
        if ready:
            time.sleep(30)
            ready, info=prerequisite()
            if ready: break
        if time.monotonic()>deadline: raise TimeoutError('24h prerequisite wait exceeded')
        time.sleep(INTERVAL)
    status('triggered'); execute()

def selftest():
    import numpy as np
    from stereo_oidn import MODEL_IDS
    from stereo_oidn.oidn_weights import OFFICIAL_WEIGHT_SHA256
    check_frozen(); assert all(m in MODEL_IDS for m in MODELS)
    assert sha(WEIGHTS)==OFFICIAL_WEIGHT_SHA256
    compressed_writer(ROOT/'selftest.npz',dict(test=np.array([0.,-0.,1.,2.],dtype=np.float32),keys=np.arange(8,dtype=np.uint32)))
    ready,info=prerequisite()
    save(ROOT/'selftest.json',dict(passed=True,registered_models=list(MODELS),official_weight_hash_valid=True,lossless_roundtrip=True,prerequisite_ready=ready,prerequisite_info=info))
    print(json.dumps(read(ROOT/'selftest.json')),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='setup': setup()
    elif mode=='selftest': selftest()
    elif mode=='smoke': smoke_model(sys.argv[2])
    elif mode=='watch':
        with (ROOT/'watch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: watch()
            except BaseException as error:
                status('failed',error=repr(error),traceback=traceback.format_exc()); raise
    else: raise ValueError(mode)
