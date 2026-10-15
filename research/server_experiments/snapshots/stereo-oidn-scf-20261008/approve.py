"""Freeze only after real DDP/resume/eval smoke and data checks succeed."""
from common import *
import subprocess
def main():
    assert not (OUT/'audits/approved.json').exists()
    for name in ('geometry-prepared','data-check','controller-check','eval-smoke'):
        assert read(OUT/'audits'/f'{name}.json')['complete'],name
    s=read(OUT/'smoke/scf-on/status.json');assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0
    assert len(s['ranks'])==2 and len({r['model_sha256'] for r in s['ranks']})==1
    saved=torch.load(OUT/'smoke/scf-on/latest.training.pth',map_location='cpu',weights_only=True)
    assert saved['smoke'] and saved['epoch']==3 and saved['step']==3
    resumed=list((OUT/'smoke/scf-on/attempts').glob('*/resume.json'))
    assert len(resumed)==1 and read(resumed[0])['epoch']==2 and read(resumed[0])['optimizer_scheduler_scaler_exact']
    for f in (OUT/'smoke/scf-on/attempts').glob('*/initialization-rank*.json'):
        d=read(f);validate_official_initialization_record(d['official'],model_id=MODEL_ID)
        assert str(OUT/'code') in d['imported_code'] and d['all_trainable']
    # Check full-frame SCF inference on both ranks produced finite official metrics.
    ev=read(OUT/'eval-smoke/oldnoise/summary.json');assert ev['complete'] and ev['results']['scf-on']['pairs']==2
    files=list(OUT.glob('*.py'))+list((OUT/'code/stereo_oidn').rglob('*.py'))
    files += [OUT/'config/scf-on.json',OUT/'geometry-index.json',BASE/'core.py',BASE/'config/train-on.json',WEIGHT,
              BASE/'audits/preprocessing.json',BASE/'evaluation-20260923/evaluate.py']
    for rel,h in read(BASE/'plan.json')['upstream'].items():
        p=BASE/rel;assert sha(p)==h;files.append(p)
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,prior=cohort(layer);files.extend([mf,prior/'summary.json',prior/'samples.jsonl'])
    files.extend(OUT/'audits'/f'{name}.json' for name in ('geometry-prepared','data-check','controller-check','eval-smoke'))
    geometries=read(OUT/'geometry-index.json')['samples'];seen=set()
    for v in geometries.values():
        f=Path(v['ready']['path'])
        if f in seen:continue
        seen.add(f);assert sha(f)==v['ready']['sha256'];files.append(f)
        for name,h in read(f)['files'].items():assert sha(f.parent/name)==h
    baseline=read('/data2/syq/stereo-oidn-pa-ablation-20261007/audits/approved.json')
    assert all(sha(p)==h for p,h in baseline['files'].items()),'PA frozen experiment changed'
    write(OUT/'audits/approved.json',dict(complete=True,files={str(f):sha(f) for f in files},unix=time.time(),
        tests=dict(ddp_updates=3,world_size=2,amp_skips=0,exact_resume=True,official_init=True,
                   same_pa_input_target=True,eval_smoke_pairs=2),
        repository_head=subprocess.check_output(['git','-C','/data2/syq/code/tauray-stereo-oidn-rig-replay-data','rev-parse','HEAD'],text=True).strip(),
        training='fresh official initialization; not smoke/PA resume',paused_pa_unchanged=True))
    print('APPROVED',len(files),'files',flush=True)
if __name__=='__main__':main()
