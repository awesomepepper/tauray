"""No GPU smoke can be silently substituted with CPU tests or skipped init."""
import sys,json,hashlib,time
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
mode=sys.argv[1];assert mode in ('on','off')
out=P/mode;name=f'scf-h2-{mode}';result=out/'smoke'/name
frozen=read(P/'audits/frozen.json');assert frozen['complete']
for path,h in frozen['files'].items():assert sha(path)==h,path
assert not (out/'audits/approved.json').exists()
s=read(result/'status.json')
assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0
assert s['checkpoint_writer_rank']==0 and len(s['ranks'])==2
assert len({r['model_sha256'] for r in s['ranks']})==1
assert len({tuple(r['updates']) for r in s['ranks']})==1
assert all(r['updates']==[3] for r in s['ranks'])
assert sha(s['checkpoint'])==s['checkpoint_sha256']
resumes=list((result/'attempts').glob('*/resume.json'));assert resumes
assert any(read(p)['epoch']==2 and read(p)['optimizer_scheduler_scaler_exact'] and read(p)['ranks_rng_restored']==2 for p in resumes)
for p in (result/'attempts').glob('*/initialization-rank*.json'):
    d=read(p);assert d['imported_code']==str(P/'code/stereo_oidn/scf_h2_model.py')
    assert d['all_trainable'] and d['official']['application']['matched_tensor_count']==32
e=read(out/'audits/eval-smoke-epoch3.json');assert e['complete'] and e['world_size']==2 and e['pairs']==2
assert e['checkpoint']['sha256']==s['checkpoint_sha256']
assert not (out/'results').exists(), 'Formal output already exists before approval'
(out/'audits/approved.json').write_text(json.dumps(dict(complete=True,files=frozen['files'],
    mode=mode,ddp_fullframe_smoke=True,exact_resume=True,rank0_only_checkpoint=True,
    smoke_not_formal_initialization=True,unix=time.time()),indent=2)+'\n')
print('APPROVED',mode)
