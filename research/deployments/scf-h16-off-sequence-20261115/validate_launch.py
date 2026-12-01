from common import *


def main():
    source_audit();cfg=CONFIG
    assert cfg['world_size']==1 and cfg['gradient_accumulation']==8 and cfg['global_pair_batch']==8
    assert read(RUN/'audits/model-tests.json')['complete']
    data=read(RUN/'audits/data.json');assert data['complete'] and data['geometry_scale']==16 and data['reuse']=='off'
    s=read(RUN/'smoke/status.json');assert s['stage']=='complete' and s['epoch']==2 and s['world_size']==1
    assert s['successful_updates']==2 and s['amp_skips']==0
    full=torch.load(RUN/'smoke/latest.training.pth',map_location='cpu',weights_only=True)
    assert full['smoke'] and full['scheduler']['last_epoch']==2 and full['scaler']['scale']==65536.
    resumes=list((RUN/'smoke/attempts').glob('*/resume.json'));assert len(resumes)==1
    r=read(resumes[0]);assert r['epoch']==1 and r['optimizer_scheduler_scaler_exact'] and r['existing_rank_rng_exact']
    assert r['old_world_size']==r['new_world_size']==1
    gradients=list((RUN/'smoke/attempts').glob('*/gradients-rank*-epoch-*.json'));assert len(gradients)==2
    for p in gradients:
        checks=read(p);assert len(checks)==1
        for n in cfg['required_gradient_parameters']:
            q=checks[0][n];assert q['updated'] and q['grad_nonzero']>0 and math.isfinite(q['grad_norm'])
    if cfg['local_fusion']:assert torch.count_nonzero(full['model_state']['network.local_fusion.0.weight'][:,96:])>0
    ev=read(RUN/'eval-smoke/summary.json');assert ev['complete'] and set(ev['results']['train-smoke'])=={'noisy',cfg['evaluation_label']}
    assert not (RUN/'results/latest.training.pth').exists()
    net=Pair();assert state_hash(net)==full['initial_sha256'] and state_hash(net)!=full['model_sha256']
    write(RUN/'audits/approved.json',dict(complete=True,world_sizes=[1],formal_fresh_initialization=True,
          initial_sha256=state_hash(net),sources=record(RUN/'audits/sources.json'),smoke_state=record(RUN/'smoke/latest.training.pth'),
          single_gpu_resume=True,dual_validation='automatically required before first two-GPU use, after GPU0 is idle',unix=time.time()))
    print('SINGLE GPU LAUNCH GATE PASSED',RUN.name,flush=True)


if __name__=='__main__':main()
