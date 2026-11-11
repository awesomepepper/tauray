#!/usr/bin/env python3
"""Bounded H1 strict-load, original PyTorch quality, and one-step training probes."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from migrate_rtx4090_h1 import SOURCE, DEP, MAIN, CP, CP_SHA, ROOT, read, write, sha, audit_deployment, relocate
from relocate_rtx4090_checkpoints import tensor_hash


def load_context():
    sys.path.insert(0, str(DEP / 'on'))
    import common as c
    assert Path(c.__file__).resolve() == DEP / 'on/common.py'
    return c


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def equality(a,b):
    import torch
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equality(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(equality(x,y) for x,y in zip(a,b))
    return a==b


def strict(c):
    import torch
    checkpoint = SOURCE / CP
    full = SOURCE / 'on/results/scf-h1-on/latest.training.pth'
    assert sha(checkpoint) == CP_SHA
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = torch.load(full, map_location='cpu', weights_only=True)
    status = read(SOURCE / 'on/results/scf-h1-on/status.json')
    assert saved['epoch'] == state['epoch'] == status['epoch'] == 2000
    assert saved['smoke'] is state['smoke'] is False
    assert saved['config'] == state['config']
    assert state['checkpoint']['sha256'] == CP_SHA
    assert Path(relocate(state['checkpoint']['path'])).resolve() == checkpoint.resolve()
    cfg = read(SOURCE / 'on/config/scf-h1-on.json')
    different = {k:dict(frozen=cfg[k],run=saved['config'][k]) for k in cfg if cfg[k]!=saved['config'][k]}
    # Freeze preceded hardware assignment. The exact saved run configuration
    # is preserved separately; numerical/training fields must still match.
    assert set(different) == {'execution','gpu_uuid'}, different
    attempt_cfg = checkpoint.parents[1] / 'config.json'
    assert read(attempt_cfg) == saved['config'], attempt_cfg
    assert equality(saved['model_state'], state['model_state'])
    net = c.Pair()
    assert c.state_hash(net) == state['initial_sha256']
    net.load_state_dict(saved['model_state'], strict=True)
    assert c.state_hash(net) == state['model_sha256'] == saved['model_sha256'] == status['model_sha256']
    optimizer = torch.optim.Adam(net.parameters(), lr=1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],
        total_steps=cfg['epochs'],pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    scaler = torch.amp.GradScaler('cpu');scaler.load_state_dict(state['scaler'])
    assert equality(optimizer.state_dict(),state['optimizer'])
    assert equality(scheduler.state_dict(),state['scheduler'])
    assert equality(scaler.state_dict(),state['scaler'])
    assert len(state['ranks'])==2 and all(torch.is_tensor(r[k]) for r in state['ranks'] for k in ('cpu_rng','cuda_rng'))
    for group in state['optimizer']['state'].values():
        assert all(bool(torch.isfinite(v).all()) for v in group.values() if torch.is_tensor(v))
    report = dict(complete=True,checkpoint_sha256=CP_SHA,full_state_sha256=sha(full),epoch=2000,
                  strict_load=True,model_sha256=c.state_hash(net),model_state_matches_full=True,
                  optimizer_scheduler_scaler_exact=True,original_rank_rng_states=2,
                  frozen_vs_run_metadata=different,attempt_config_exact=True,
                  all_tensor_sha256=tensor_hash(state))
    return net, state, report


def quality(c,net,out):
    import torch
    import numpy as np
    ev = module('h1_quality_metrics',c.BASE/'evaluation-20260923/evaluate.py')
    results = []
    net=net.cuda().half().eval()
    with torch.inference_mode():
        for cohort in ('oldnoise','kitchen'):
            manifest,_=c.cohort(cohort)
            sample=read(manifest)['samples'][0]
            x,unused,noisy,target,exposure,_=ev.load_sample(sample,{})
            del unused,noisy
            g={k:v[None].cuda().float() for k,v in c.load_geometry(sample,read(c.OUT/'geometry-index.json')['samples']).items()}
            output=ev.infer(net,x,g,exposure)
            assert output.shape==target.shape and bool(torch.isfinite(output).all())
            a=ev.transform_feature(output,'hdr','srgb',1.);b=ev.transform_feature(target,'hdr','srgb',1.)
            values=[dict(hdr_rmse=float((output[e].double()-target[e].double()).square().mean().sqrt()),
                psnr=float(ev.compare_images(a[e:e+1],b[e:e+1],'psnr')),
                ssim=float(ev.compare_images(a[e:e+1],b[e:e+1],'ssim'))) for e in range(2)]
            old=read(SOURCE/f'on/evaluation/epoch-2000/{cohort}/rank0/000.json')
            assert old['sample']==sample['id'] and old['checkpoint_sha256']==CP_SHA
            delta=[dict(hdr_relative=y['hdr_rmse']/v['hdr_rmse']-1,psnr_delta=y['psnr']-v['psnr'],ssim_delta=y['ssim']-v['ssim']) for v,y in zip(old['metrics'],values)]
            passed=all(d['hdr_relative']<.005 and d['psnr_delta']>-.01 and d['ssim_delta']>-.0001 for d in delta)
            row=dict(cohort=cohort,sample=sample['id'],metrics=values,source_metrics=old['metrics'],delta=delta,passed=passed)
            results.append(row);write(out/'quality.json',dict(complete=False,samples=results))
            assert passed,row
            print('QUALITY',cohort,'PASS',flush=True)
            del x,g,output,target,a,b
    write(out/'quality.json',dict(complete=True,samples=results,scope='original frozen PyTorch H1, real full-resolution H1 cache; 2 pairs, not full evaluation',
          peak_memory_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__,gpu=torch.cuda.get_device_name()))


def smoke(c,net,state,out):
    import torch
    # Independent smoke starting from epoch-2000 weights; the finished OneCycle
    # schedule is NOT extended. Preserve original state and all optimizer data.
    net=net.cuda().float().train()
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-6)
    optimizer.load_state_dict(state['optimizer'])
    for group in optimizer.param_groups:group['lr']=1e-6
    scaler=torch.amp.GradScaler(init_scale=32.)
    objective=c.base.official_loss().cuda()
    batch=torch.utils.data.default_collate([c.Dataset(smoke=True)[0]])
    x,y,g=c.to_device(batch,'cuda')
    before=c.state_hash(net);optimizer.zero_grad(set_to_none=True)
    for micro in range(8):
        with torch.autocast('cuda'):
            output=net(x,g);loss=objective(output.flatten(0,1),y.flatten(0,1))
        assert bool(torch.isfinite(loss))
        scaler.scale(loss/8).backward()
        print('SMOKE micro',micro+1,'loss',float(loss.detach()),flush=True)
        del output
    scaler.unscale_(optimizer)
    assert all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None)
    scaler.step(optimizer);scaler.update()
    after=c.state_hash(net);assert after!=before
    checkpoint=out/'smoke.training.pth'
    saved=dict(model_state=net.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
               source_checkpoint_sha256=CP_SHA,source_epoch=2000,independent_smoke=True,global_pair_batch=8,
               micro_pair_batch=1,gradient_accumulation=8,learning_rate=1e-6,repeated_sample=batch['id'])
    torch.save(saved,checkpoint)
    restored=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net.load_state_dict(restored['model_state'],strict=True);optimizer.load_state_dict(restored['optimizer']);scaler.load_state_dict(restored['scaler'])
    assert c.state_hash(net)==after and equality(optimizer.state_dict(),restored['optimizer']) and equality(scaler.state_dict(),restored['scaler'])
    write(out/'training-smoke.json',dict(complete=True,optimizer_updated=True,model_optimizer_scaler_restore=True,
          global_pair_batch=8,micro_pair_batch=1,gradient_accumulation=8,steps=1,loss=float(loss.detach()),
          checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),peak_memory_bytes=torch.cuda.max_memory_allocated(),
          formal_continuation=False,original_state_untouched=True))


def relocate_state(state,out):
    import torch
    def visit(value):
        if isinstance(value,str):return relocate(value)
        if isinstance(value,dict):return {k:visit(v) for k,v in value.items()}
        if isinstance(value,list):return [visit(v) for v in value]
        if isinstance(value,tuple):return tuple(visit(v) for v in value)
        return value
    migrated=visit(state)
    cfg=migrated['config']
    cfg.update(world_size=1,per_rank_pair_batch=1,gradient_accumulation=8,
               execution='single GPU; microbatch1 pair; accumulation8; global8 pairs',
               gpu_uuid='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad',
               output=str(out/'future-training-output'))
    assert cfg['global_pair_batch']==cfg['gradient_accumulation']*cfg['world_size']*cfg['micro_pair_batch']
    migrated['migration']=dict(original_config=state['config'],original_world_size=2,
        original_rank_rng_retained=True,bitwise_continuation=False,
        finished_schedule=True,formal_training_started=False)
    assert tensor_hash(migrated)==tensor_hash(state)
    destination=out/'scf-h1-on.training.pth'
    torch.save(migrated,destination)
    restored=torch.load(destination,map_location='cpu',weights_only=True)
    assert tensor_hash(restored)==tensor_hash(state) and restored['config']==cfg
    write(out/'single-gpu-config.json',cfg)
    write(out/'relocated-state.json',dict(complete=True,path=str(destination.resolve()),sha256=sha(destination),
        tensor_sha256=tensor_hash(restored),all_tensors_unchanged=True,config_matches=True,
        original_state_untouched=True,epoch=2000,schedule_exhausted=True,formal_training_started=False))


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['load','quality','train-smoke','relocate-state'],default='load')
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    source_audit=audit_deployment()
    from audit_rtx4090_sources import audit
    main_audit=audit(MAIN)
    c=load_context();net,state,record=strict(c)
    write(a.output/'load.json',dict(**record,source_audit=source_audit,main_source_audit=main_audit))
    write(a.output/'run-config.json',json.loads(relocate(json.dumps(state['config']))))
    print('STRICT LOAD / FULL STATE PASS',flush=True)
    if a.mode=='quality':quality(c,net,a.output)
    if a.mode=='train-smoke':smoke(c,net,state,a.output)
    if a.mode=='relocate-state':relocate_state(state,a.output)
    assert sha(SOURCE/'on/results/scf-h1-on/latest.training.pth')==record['full_state_sha256']


if __name__=='__main__':
    main()
