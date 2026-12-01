"""Verified three-rank continuation with unchanged effective batch of eight."""
import fcntl,json,os,shutil,signal,sys,time,traceback
from pathlib import Path
import control_core as c

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'h8-lsd-off'
AUDIT=Path('/ssd3/syq/scf-h8-lsd-off-20261118/three-gpu-audit-20261126')
GPUS=['GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad',
      'GPU-7b2f3b15-f67f-60df-029f-e11c6da9a225',
      'GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633']

def command(*args):
    return [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=3',
            'train.py','--allow-world-size-change',*args]

def verify_probe():
    import torch
    d=RUN/'migration-probe'
    origin=torch.load(d/'origin.training.pth',map_location='cpu',weights_only=True)
    saved=torch.load(d/'latest.training.pth',map_location='cpu',weights_only=True)
    assert origin['epoch']==1013 and saved['epoch']==1015
    assert saved['config']['world_size']==3 and saved['config']['per_rank_pair_batch']==[3,3,2]
    assert saved['config']['global_pair_batch']==8 and saved['step']==origin['step']+48
    assert saved['scheduler']['last_epoch']==origin['scheduler']['last_epoch']+2
    assert saved['successful_updates']>origin['successful_updates']
    assert saved['successful_updates']-origin['successful_updates']+saved['amp_skips']-origin['amp_skips']==48
    assert len(saved['ranks'])==3 and {r['model_sha256'] for r in saved['ranks']}=={saved['model_sha256']}
    assert all(r['updates']==[saved['successful_updates']] for r in saved['ranks'])
    assert [r['real_pairs'] for r in saved['ranks']]==[72,72,48]
    assert [r['padded_pairs'] for r in saved['ranks']]==[0,0,24]
    resumes=[c.read(p) for p in (d/'attempts').glob('*/resume.json')]
    assert sorted((r['epoch'],r['old_world_size'],r['new_world_size']) for r in resumes)==[(1013,1,3),(1014,3,3)]
    assert all(r['optimizer_scheduler_scaler_exact'] and r['existing_rank_rng_exact'] for r in resumes)
    assert c.sha(RUN/'results/latest.training.pth')==c.sha(d/'origin.training.pth')
    assert c.sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
    proof=dict(complete=True,origin_epoch=1013,probe_epoch=1015,world_size=3,
               global_pair_batch=8,pairs_per_rank=[3,3,2],ranks_equal=True,
               exact_state_restore=True,three_rank_restart=True,formal_probe_not_promoted=True,
               resumes=resumes,origin_sha256=c.sha(d/'origin.training.pth'),
               validated_sha256=c.sha(d/'latest.training.pth'),unix=time.time())
    c.write(AUDIT/'three-gpu-validation.json',proof)
    gate=c.audit(RUN);gate['world_sizes']=sorted(set(gate['world_sizes']+[3]))
    gate['three_gpu_validation']=dict(path=str(AUDIT/'three-gpu-validation.json'),sha256=c.sha(AUDIT/'three-gpu-validation.json'))
    c.write(RUN/'audits/approved.json',gate)

def main():
    locks=[]
    for p in [ROOT/'controller.lock',Path('/ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-gpu0-gpu1.lock')]+[Path('/ssd8/syq/gpu-training-leases')/(u+'.lock') for u in GPUS]:
        f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    c.ACTIVE=RUN
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,c.pause)
    if (ROOT/'PAUSE').exists() or (RUN/'PAUSE_AFTER_EPOCH').exists():c.status('paused');return
    for p,h in c.read(ROOT/'execution-sources.json').items():assert c.sha(p)==h,p
    c.audit(RUN)
    plan=c.read(ROOT/'plan.json');plan['gpu_uuid']=GPUS;plan['gpu0_uuid']=GPUS[-1]
    watch=c.Watch(plan)
    def launch(cmd,world,label):
        if c.STOP:return False
        if not c.wait_devices(world,plan,watch):return False
        c.launch(cmd,RUN,world,plan,watch,label)
        return not c.STOP and not (RUN/'PAUSE_AFTER_EPOCH').exists()
    if 3 not in c.audit(RUN)['world_sizes']:
        if not launch([sys.executable,'audit_data.py'],1,'three-entry-data-audit'):return
        if not launch([sys.executable,'-c','import torch; assert torch.cuda.device_count()==3'],3,'three-device-check'):return
        d=Path(c.read(RUN/'storage.json')['root'])/'migration-probe'
        src=RUN/'results/latest.training.pth';assert c.read(RUN/'results/status.json')['epoch']==1013
        # A storage-only pause can retain the completed first probe epoch.
        reusable=(d/'origin.training.pth').exists() and (d/'latest.training.pth').exists() and c.sha(d/'origin.training.pth')==c.sha(src)
        epoch=c.read(d/'status.json')['epoch'] if reusable and (d/'status.json').exists() else 1013
        reusable=reusable and epoch in (1013,1014,1015)
        if not reusable:
            if d.exists():d.rename(d.with_name(d.name+'-archived-'+str(time.time_ns())))
            d.mkdir();shutil.copy2(src,d/'origin.training.pth');shutil.copy2(src,d/'latest.training.pth')
            epoch=1013
        if epoch<1014 and not launch(command('--probe-migration','--result-dir','migration-probe','--stop-after','1014'),3,'three-probe-first'):return
        if epoch<1015 and not launch(command('--probe-migration','--result-dir','migration-probe','--stop-after','1015'),3,'three-probe-restart'):return
        verify_probe()
    c.write(ROOT/'runtime.json',dict(world_size=3,gpu_uuid=GPUS,global_pair_batch=8,pairs_per_rank=[3,3,2],unix=time.time()))
    (RUN/'AUTO_DUAL_AFTER_EPOCH').unlink(missing_ok=True)
    if not c.complete(RUN):
        if not launch(command(),3,'train-three'):return
    if not c.complete(RUN):c.status('paused');return
    if not (RUN/'evaluation/epoch-2000/summary.json').exists():
        if not launch([sys.executable,'evaluate.py'],1,'evaluate'):return
    ev=c.read(RUN/'evaluation/epoch-2000/summary.json')
    assert ev['complete'] and set(ev['results'])=={'kitchen','oldnoise','newnoise','newpose'}
    assert ev['protocol']['checkpoint']['sha256']==c.read(RUN/'results/status.json')['checkpoint_sha256']
    c.status('complete',completed=['h8-lsd-off'])

if __name__=='__main__':
    try:main()
    except BlockingIOError:sys.exit('Another controller owns a required queue/GPU lease.')
    except Exception:
        error=traceback.format_exc();c.status('failed',error=error);print(error,flush=True);raise
