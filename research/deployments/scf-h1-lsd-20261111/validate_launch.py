from common import *
import subprocess,importlib.metadata,shutil,datetime

def main():
    sources=source_audit();cfg=read(RUN/'config.json')
    assert cfg['world_size']==1 and cfg['gradient_accumulation']==8 and cfg['global_pair_batch']==8
    assert cfg['model_id']==MODEL_ID and cfg['scaler_init']==65536.
    model=read(RUN/'audits/model-tests.json');data=read(RUN/'audits/data.json')
    assert model['complete'] and data['complete'] and data['geometry_scale']==1 and not data['geometry_interpolated']
    assert data['cohort_sizes']==dict(train=192,kitchen=32,oldnoise=24,newnoise=24,newpose=24)
    s=read(RUN/'smoke/status.json');assert s['stage']=='complete' and s['epoch']==2 and s['successful_updates']==2 and s['amp_skips']==0
    full=torch.load(RUN/'smoke/latest.training.pth',map_location='cpu',weights_only=True)
    assert full['smoke'] and full['epoch']==2 and full['scheduler']['last_epoch']==2 and full['scaler']['scale']==65536.
    resumes=list((RUN/'smoke/attempts').glob('*/resume.json'));assert resumes
    for p in resumes:
        a=read(p);assert a['optimizer_scheduler_scaler_exact'] and a['existing_rank_rng_exact'] and a['epoch']==1
    gradients=list((RUN/'smoke/attempts').glob('*/gradients-epoch-*.json'));assert len(gradients)==2
    for p in gradients:
        rows=read(p);assert len(rows)==1
        for name in ('network.local_fusion.0.weight','network.local_fusion.2.weight','network.mono.enc_conv0.weight','network.mono.dec_conv1a.weight','network.mono.dec_conv0.weight'):
            q=rows[0][name];assert q['updated'] and q['grad_nonzero']>0 and math.isfinite(q['grad_norm'])
    ev=read(RUN/'eval-smoke/summary.json');assert ev['complete']
    assert set(ev['results']['train-smoke'])=={'noisy','h1-base','h1-lsd'}
    assert not (RUN/'results/latest.training.pth').exists()
    net=Pair();assert state_hash(net)==full['initial_sha256'] and state_hash(net)!=full['model_sha256']
    validate_official_initialization_record(net.initialization,model_id=MODEL_ID)
    write(RUN/'audits/approved.json',dict(complete=True,world_size=1,formal_fresh_initialization=True,initial_sha256=state_hash(net),official_initialization=net.initialization,smoke_state=record(RUN/'smoke/latest.training.pth'),sources=record(RUN/'audits/sources.json'),single_gpu_resume=True,dual_gpu_checks='deferred until user requests transition',smoke_peak_allocated_gib=s['ranks'][0]['peak_allocated_gib'],smoke_peak_reserved_gib=s['ranks'][0]['peak_reserved_gib'],unix=time.time()))
    write(RUN/'launch-record.json',dict(time_shanghai=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),command=['tmux','new-session','-d','-s','scf-h1-lsd-on',f'bash {RUN}/launch.sh'],train_command=[sys.executable,'-u',str(RUN/'train.py')],automatic_evaluation_command=[sys.executable,'-u',str(RUN/'evaluate.py')],python=sys.executable,python_version=sys.version,torch=torch.__version__,gpu_uuid=cfg['gpu_uuid'],hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv'],text=True),git_base_commit=sources['git_base_commit'],source_hashes=record(RUN/'audits/sources.json'),packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},disk_free_gib=shutil.disk_usage(RUN).free/2**30))
    print('H1 LS-D SINGLE GPU LAUNCH GATE PASSED',flush=True)
if __name__=='__main__':main()
