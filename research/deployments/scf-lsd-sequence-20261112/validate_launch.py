"""Require genuine dual-GPU full-frame updates, exact resume, and evaluation."""
from common import *


def main():
    source_audit();cfg=read(RUN/'config.json')
    assert cfg['world_size']==2 and cfg['gradient_accumulation']==4 and cfg['global_pair_batch']==8
    assert cfg['model_id']==MODEL_ID and cfg['scaler_init']==65536.
    model=read(RUN/'audits/model-tests.json');data=read(RUN/'audits/data.json')
    assert model['complete'] and data['complete'] and data['geometry_scale']==SCALE and data['reuse']==REUSE
    assert data['cohort_sizes']==dict(train=192,kitchen=32,oldnoise=24,newnoise=24,newpose=24)
    status=read(RUN/'smoke/status.json')
    assert status['stage']=='complete' and status['epoch']==2 and status['successful_updates']==2 and status['amp_skips']==0
    assert status['world_size']==2 and len(status['ranks'])==2
    assert len({r['model_sha256'] for r in status['ranks']})==1
    full=torch.load(RUN/'smoke/latest.training.pth',map_location='cpu',weights_only=True)
    assert full['smoke'] and full['epoch']==2 and full['scheduler']['last_epoch']==2
    assert full['scaler']['scale']==65536. and full['successful_updates']==2
    resumes=list((RUN/'smoke/attempts').glob('*/resume.json'));assert len(resumes)==1
    resume=read(resumes[0])
    assert resume['epoch']==1 and resume['old_world_size']==resume['new_world_size']==2
    assert resume['optimizer_scheduler_scaler_exact'] and resume['existing_rank_rng_exact']
    gradients=list((RUN/'smoke/attempts').glob('*/gradients-rank*-epoch-*.json'));assert len(gradients)==4
    required=('network.local_fusion.0.weight','network.local_fusion.2.weight',
              'network.mono.enc_conv0.weight','network.mono.dec_conv1a.weight','network.mono.dec_conv0.weight')
    for p in gradients:
        rows=read(p);assert len(rows)==1
        for name in required:
            q=rows[0][name];assert q['updated'] and q['grad_nonzero']>0 and math.isfinite(q['grad_norm'])
    assert torch.count_nonzero(full['model_state']['network.local_fusion.0.weight'][:,64:])>0
    ev=read(RUN/'eval-smoke/summary.json');assert ev['complete']
    assert set(ev['results']['train-smoke'])=={'noisy',f'h{SCALE}-lsd-reuse-{REUSE}'}
    assert not (RUN/'results/latest.training.pth').exists()
    net=Pair();assert state_hash(net)==full['initial_sha256'] and state_hash(net)!=full['model_sha256']
    validate_official_initialization_record(net.initialization,model_id=MODEL_ID)
    write(RUN/'audits/approved.json',dict(complete=True,world_size=2,formal_fresh_initialization=True,
          initial_sha256=state_hash(net),official_initialization=net.initialization,
          smoke_state=record(RUN/'smoke/latest.training.pth'),sources=record(RUN/'audits/sources.json'),
          dual_gpu_resume=True,rank_models_equal=True,gradient_checks_all_ranks=True,
          data_reuse=REUSE,geometry_scale=SCALE,unix=time.time()))
    print('DUAL GPU LAUNCH GATE PASSED',RUN.name,flush=True)


if __name__=='__main__':main()
