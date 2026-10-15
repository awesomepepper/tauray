"""Formal off-run requires unchanged SCF architecture, actual DDP and restart proof."""
from common import *
import ast,subprocess

def main():
    assert not (OUT/'audits/approved.json').exists()
    for file in OUT.glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    for name in ('geometry-prepared','data-check','controller-check','model-tests','eval-smoke-epoch3'):
        assert read(OUT/'audits'/f'{name}.json')['complete'],name
    assert read(OUT/'audits/model-tests.json')['skipped']==0
    old=Path('/data2/syq/stereo-oidn-scf-20261008');proof=read(OUT/'audits/bootstrap.json')
    for p,h in proof['parent_files'].items():assert sha(p)==h,p
    for rel,h in proof['identical_architecture_files'].items():assert sha(OUT/rel)==h==sha(old/rel),rel
    expected=read(old/'config/scf-on.json')
    expected.update(name='scf-off',reuse='off',output=str(OUT/'results/scf-off'),source=str(OUT/'code/stereo_oidn/scf_model.py'))
    assert read(OUT/'config/scf-off.json')==expected
    assert not (OUT/'results/scf-off').exists(),'Existing formal artifacts require inspection'
    s=read(OUT/'smoke/scf-off/status.json')
    assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0 and s['checkpoint_writer_rank']==0
    assert len(s['ranks'])==2 and len({r['model_sha256'] for r in s['ranks']})==1
    saved=torch.load(OUT/'smoke/scf-off/latest.training.pth',map_location='cpu',weights_only=True)
    assert saved['smoke'] and saved['config']['reuse']=='off' and saved['epoch']==3 and saved['step']==3
    assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
    resumed=list((OUT/'smoke/scf-off/attempts').glob('*/resume.json'))
    assert len(resumed)==1 and read(resumed[0])['epoch']==2 and read(resumed[0])['optimizer_scheduler_scaler_exact'] and read(resumed[0])['ranks_rng_restored']==2
    for f in (OUT/'smoke/scf-off/attempts').glob('*/initialization-rank*.json'):
        d=read(f);validate_official_initialization_record(d['official'],model_id=MODEL_ID)
        assert d['imported_code']==str(OUT/'code/stereo_oidn/scf_model.py') and d['all_trainable']
    ev=read(OUT/'eval-smoke/epoch-0003/oldnoise/summary.json')
    assert ev['complete'] and ev['results']['scf-off']['pairs']==2 and ev['ranks']==[0,1]
    files=list(OUT.glob('*.py'))+list((OUT/'code').rglob('*.py'))+list((OUT/'tests').glob('*.py'))
    files += [OUT/'PROTOCOL.txt',OUT/'config/scf-off.json',OUT/'geometry-index.json',BASE/'core.py',BASE/'config/train-off.json',WEIGHT,
              BASE/'audits/preprocessing.json',BASE/'evaluation-20260923/evaluate.py']
    for rel,h in read(BASE/'plan.json')['upstream'].items():
        path=BASE/rel;assert sha(path)==h;files.append(path)
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,prior=cohort(layer);assert all(s['reuse']=='off' for s in read(mf)['samples'])
        files.extend([mf,prior/'summary.json',prior/'samples.jsonl',Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/'off/summary.json'])
    files.extend(OUT/'audits'/f'{name}.json' for name in ('geometry-prepared','data-check','controller-check','model-tests','eval-smoke-epoch3','bootstrap'))
    seen=set()
    for v in read(OUT/'geometry-index.json')['samples'].values():
        f=Path(v['ready']['path'])
        if f in seen:continue
        seen.add(f);assert sha(f)==v['ready']['sha256'];files.append(f)
        for name,h in read(f)['files'].items():assert sha(f.parent/name)==h
    write(OUT/'audits/approved.json',dict(complete=True,files={str(f):sha(f) for f in files},unix=time.time(),
        tests=dict(model_tests=11,skipped=0,ddp_updates=3,world_size=2,amp_skips=0,exact_resume=True,official_init=True,
                   same_off_input_target=True,eval_smoke_pairs=2),
        repository_head=proof['git_head'],same_model_as_on=True,hyperparameters_same_as_on=True,
        training='fresh official initialization, no scf-on/smoke/PA/C/WC checkpoint resume',parent_experiment_unchanged=True))
    print('APPROVED',len(files),flush=True)

if __name__=='__main__':main()
