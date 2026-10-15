"""Approve only the reviewed scheduling delta after stop/eval/resume smoke."""
import ast,hashlib,json,time,shutil
from pathlib import Path
import torch
import controller as c
P=c.P
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert (P/'PAUSED').exists()
    old=c.read(P/'audits/before-1500-schedule/audits/approved.json')
    changed={str(P/n) for n in ('train.py','evaluate.py','controller.py','check_controller.py')}
    actual={p for p,h in old['files'].items() if sha(p)!=h}
    assert actual==changed,(actual,changed)
    for file in P.glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    assert c.read(P/'audits/controller-stages-check.json')['tests']==12
    for phase in ('smoke-stop','eval-smoke-stop','smoke-continue'):
        job=c.read(P/'jobs'/f'{phase}.json');assert job['stage']=='complete' and job['returncode']==0 and not c.alive(job)
    first=c.read(P/'smoke/scf-on/milestones/epoch-0004.json')
    last=c.read(P/'smoke/scf-on/milestones/epoch-0005.json')
    assert first['stage']=='paused_for_evaluation' and first['total_epochs']==5
    assert last['stage']=='complete' and last['epoch']==5 and last['step']==5 and last['amp_skips']==0
    ev=c.read(P/'audits/eval-smoke-epoch4.json')
    assert ev['complete'] and ev['world_size']==2 and ev['checkpoint']['sha256']==first['checkpoint_sha256']
    full=torch.load(P/'smoke/scf-on/latest.training.pth',map_location='cpu',weights_only=True)
    assert full['smoke'] and full['epoch']==5
    resume=c.read(Path(full['checkpoint']['path']).parent.parent/'resume.json')
    assert resume['epoch']==4 and resume['optimizer_scheduler_scaler_exact'] and resume['ranks_rng_restored']==2
    # Formal checkpoint/config and every model/loss/preprocessing implementation stayed unchanged.
    pause=c.read(P/'audits/before-1500-schedule/pause.json')
    assert sha(P/'results/scf-on/latest.training.pth')==pause['sha256']
    formal=torch.load(P/'results/scf-on/latest.training.pth',map_location='cpu',weights_only=True)
    assert formal['epoch']==1195 and not formal['smoke'] and formal['config']['epochs']==2000
    assert formal['config']==c.read(P/'config/scf-on.json')
    for epoch in (1500,2000):assert not (P/'evaluation'/f'epoch-{epoch}'/'results-summary.json').exists()
    assert c.available(), 'both GPUs must be free before approval'
    proof=dict(complete=True,unix=time.time(),controller_tests=12,stop_epoch_smoke=4,resume_epoch_smoke=4,
               final_epoch_smoke=5,dual_gpu_eval_pairs=2,exact_optimizer_scheduler_scaler_resume=True,
               unchanged_formal_checkpoint=pause,changed_files=sorted(changed),
               phases=list(c.PHASES),total_epochs_unchanged=2000,hyperparameters_unchanged=True)
    c.write(P/'audits/stages-preflight.json',proof)
    files={p:sha(p) for p in old['files']}
    for name in ('approve_stages.py','migrate_stages.py','audits/controller-stages-check.json','audits/eval-smoke-epoch4.json','audits/stages-preflight.json'):
        files[str(P/name)]=sha(P/name)
    new=dict(old,files=files,unix=time.time(),stage_update=proof)
    c.write(P/'audits/approved.json',new)
    schedule=c.read(P/'audits/schedule.json')
    schedule.update(phases=list(c.PHASES),stop_after_epoch=1500,total_epochs=2000,
        after_train='each checkpoint: four fixed reuse-on cohorts, 104 stereo pairs, two-GPU sharded evaluation',
        reports={str(e):str(P/'evaluation'/f'epoch-{e}'/'RESULTS.txt') for e in (1500,2000)},modified_unix=time.time())
    c.write(P/'audits/schedule.json',schedule)
    job=c.read(P/'jobs/train.json');job.update(stage='paused_for_schedule_migration',paused_epoch=1195,finished=time.time())
    c.write(P/'jobs/train.json',job)
    # Retain the maintenance marker in the audit directory rather than deleting it.
    (P/'PAUSED').replace(P/'audits/before-1500-schedule/PAUSED.completed')
    c.tick()
    print(json.dumps(c.read(P/'queue-status.json'),indent=2))
if __name__=='__main__':main()
