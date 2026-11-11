"""Require actual off-data, official-init, DDP optimization/resume and eval smoke."""
import ast, hashlib, json, sys, time
from pathlib import Path
import torch
P=Path(__file__).resolve().parent
S=Path('/data2/syq/stereo-oidn-scf-h4-off-20261022')
H=Path('/data2/syq/stereo-oidn-high-ft-off-20261022')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
assert read(S/'audits/model-tests.json')['complete'] and read(S/'audits/model-tests.json')['skipped']==0
assert read(S/'off/audits/data-check.json')['complete']
assert read(H/'cpu-preflight.json')['complete']
parents=read(P/'setup-audit.json')['parents']
for f,h in parents.items():assert sha(f)==h,('parent source changed',f)
records={}
for root,out,name,old,cfgpath,oldcfgpath in [
    (S,S/'off','scf-h4-off',Path('/data2/syq/stereo-oidn-scf-h4-20261020'),S/'off/config/scf-h4-off.json',Path('/data2/syq/stereo-oidn-scf-h4-20261020/on/config/scf-h4-on.json')),
    (H,H,'high-ft-off',Path('/data2/syq/stereo-oidn-high-ft-20261021'),H/'config/high-ft-off.json',Path('/data2/syq/stereo-oidn-high-ft-20261021/config/high-ft-on.json'))]:
    cfg,previous=read(cfgpath),read(oldcfgpath)
    allowed={'name','reuse','output','source','source_mono_config','train_manifest','test_manifest'}
    assert {k:v for k,v in cfg.items() if k not in allowed}=={k:v for k,v in previous.items() if k not in allowed}
    assert cfg['reuse']=='off' and cfg['epochs']==2000 and cfg['world_size']==2 and cfg['global_pair_batch']==8
    assert not Path(cfg['output']).exists(),'Formal state must not preexist fresh launch'
    r=out/'smoke'/name;s=read(r/'status.json')
    assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0 and s['checkpoint_writer_rank']==0
    assert len(s['ranks'])==2 and len({a['model_sha256'] for a in s['ranks']})==1
    assert all(min(a['updates'])>0 for a in s['ranks'])
    resumes=list((r/'attempts').glob('*/resume.json'));assert len(resumes)==1
    rr=read(resumes[0]);assert rr['epoch']==2 and rr['optimizer_scheduler_scaler_exact'] and rr['ranks_rng_restored']==2
    inits=[read(f) for f in (r/'attempts').glob('*/initialization-rank*.json')]
    assert len(inits)==4 and all(a['all_trainable'] for a in inits)
    for a in inits:
        if name=='scf-h4-off':
            assert a['official']['application']['matched_tensor_count']==32
            assert a['imported_code']==str(S/'code/stereo_oidn/scf_h4_model.py')
        else:assert a['official']['exact_load'] and a['official']['tensors']==38
    assert read(out/'audits/eval-smoke-epoch3.json')['complete']
    saved=torch.load(r/'latest.training.pth',map_location='cpu',weights_only=True)
    assert saved['smoke'] and saved['epoch']==3 and saved['model_sha256']!=saved['initial_sha256']
    assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
    files=list(P.glob('*.py'))+list(root.glob('*.py'))+list(out.glob('*.py'))+list((root/'code').rglob('*.py'))+list((root/'tests').glob('*.py'))
    for f in files:ast.parse(f.read_text(),str(f))
    files += [cfgpath,BASE/'config/train-off.json',BASE/'config/test-off.json',S/'off/audits/data-check.json',H/'cpu-preflight.json',P/'setup-audit.json']
    if name=='scf-h4-off':files += [S/'canvas.json',S/'off/geometry-index.json',S/'audits/model-tests.json']
    files += [out/'audits/eval-smoke-epoch3.json']
    hashes=dict(parents);hashes.update({str(f):sha(f) for f in files})
    record=dict(complete=True,files=hashes,epoch=3,official_initialization=True,no_skipped_init_check=True,
        actual_off_data=True,ddp_resume_exact=True,all_trainable=True,hyperparameters_match_on=True,unix=time.time())
    write(out/('audits/approved.json' if name=='scf-h4-off' else 'approved.json'),record)
    records[name]=dict(smoke=s,resume=rr,initial_sha256=saved['initial_sha256'],config_sha256=sha(cfgpath))
# Independently authenticate reused off geometry and its actual arrays.
visited=set()
for e in read(S/'off/geometry-index.json')['samples'].values():
    p=Path(e['ready']['path'])
    if p in visited:continue
    visited.add(p);assert sha(p)==e['ready']['sha256']
    for f,h in read(p)['files'].items():assert sha(p.parent/f)==h,(p,f)
write(P/'preflight.json',dict(complete=True,models=records,geometry_entries=len(visited),unix=time.time()))
print('BOTH_OFF_MODELS_APPROVED',list(records),flush=True)
