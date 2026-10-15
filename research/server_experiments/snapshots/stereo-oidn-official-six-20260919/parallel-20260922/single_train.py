"""Single-GPU execution adapter; unchanged approved model, data and objective."""
import sys,time,faulthandler
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
sys.path.insert(0,str(ROOT))
from train import check_source,checkpoint
from torch.utils.data import DataLoader,DistributedSampler
P=Path(__file__).resolve().parent

def equivalent(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b

def main(name,smoke=False):
    faulthandler.enable();faulthandler.dump_traceback_later(240,repeat=True)
    torch.set_num_threads(4);check_source(True)
    cfg=read(P/'config'/(name+'.json'))
    assert cfg['world_size']==1 and cfg['global_pair_batch']==8 and cfg['micro_pair_batch']==1 and cfg['gradient_accumulation']==8
    if not smoke:
        approved=read(P/'approved.json');assert approved['complete']
        for rel,h in approved['files'].items():assert sha(ROOT/rel)==h,rel
    assert torch.cuda.device_count()==1
    from util import init_device
    dev=init_device(argparse.Namespace(device='cuda',deterministic=False),id=0)
    net=PairNetwork(cfg['kind']).to(dev);initial=state_hash(net)
    resume=cfg.get('resume_training_checkpoint');start_epoch=0;step=0;skips=0;prior_seconds=0
    saved=None;resume_info=None
    if resume:
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        cp=Path(saved['checkpoint']['path']);assert sha(cp)==saved['checkpoint']['sha256']
        weights=torch.load(cp,map_location='cpu',weights_only=True)
        assert weights['config']['kind']==cfg['kind'] and weights['config']['reuse']==cfg['reuse']
        assert weights['initial_sha256']==initial
        net.load_state_dict(weights['model_state'],strict=True)
        assert state_hash(net)==weights['model_sha256']
        start_epoch=int(saved['epoch']);step=int(saved['step'])
        assert step==start_epoch*24 and weights['epoch']==start_epoch
        skips=int(saved['ranks'][0]['amp_skips'])
        resume_info=dict(training_state=record(resume),weights=record(cp),epoch=start_epoch,step=step,
            model_sha256=state_hash(net),old_world_size=len(saved['ranks']),new_world_size=1,
            rng_mapping='restore former rank0; per-sample augmentation RNG unchanged',bitwise_ddp_equivalence_claimed=False)
    result=P/'smoke'/name if smoke else ROOT/'results'/name
    if resume and not smoke:
        old=read(result/'status.json');assert old['epoch']==start_epoch and old['model_sha256']==resume_info['model_sha256']
        prior_seconds=old['total_seconds']
        assert not (result/'single-gpu-config.json').exists()
    else:
        assert not result.exists(),f'Output exists: {result}'
        result.mkdir(parents=True);(result/'checkpoints').mkdir()
        write(result/'config.json',cfg)
        checkpoint(result/'initial.pth',dict(model_state=net.state_dict(),config=cfg,sha256=state_hash(net)))
    write(result/'single-gpu-config.json',cfg)
    files=[Path(__file__),P/'config'/(name+'.json')]+[ROOT/rel for rel in read(ROOT/'audits/approved.json')['code']]
    write(result/'single-gpu-source.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
    if not (result/'source.json').exists():write(result/'source.json',read(result/'single-gpu-source.json'))
    model=torch.compile(net,mode=cfg['compile'],dynamic=False)
    objective=torch.compile(official_loss().to(dev),mode=cfg['compile'],dynamic=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],total_steps=cfg['epochs'],
        pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler()
    if saved:
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        assert equivalent(optimizer.state_dict(),saved['optimizer'])
        assert equivalent(scheduler.state_dict(),saved['scheduler']) and equivalent(scaler.state_dict(),saved['scaler'])
        assert scheduler.get_last_lr()==[group['lr'] for group in optimizer.param_groups]
        torch.set_rng_state(saved['ranks'][0]['cpu_rng']);torch.cuda.set_rng_state(saved['ranks'][0]['cuda_rng'],dev)
        resume_info.update(optimizer_exact_restore=True,scheduler_exact_restore=True,scaler_exact_restore=True,
            restored_lr=scheduler.get_last_lr(),restored_updates=sorted({int(v['step']) for v in optimizer.state.values()}))
        write(result/'single-gpu-resume.json',resume_info)
    start_digest=state_hash(net);start_updates=min([int(v['step']) for v in optimizer.state.values()] or [0])
    write(result/'initialization-single-gpu.json',dict(initial_sha256=initial,start_model_sha256=start_digest,official=net.initialization,
        resume=resume_info,pid=os.getpid(),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(0),
        python=sys.executable,torch=torch.__version__,world_size=1,requires_grad=all(p.requires_grad for p in net.parameters())))
    data=PairedDataset(cfg['reuse'],smoke)
    sampler=DistributedSampler(data,num_replicas=1,rank=0,shuffle=True,seed=cfg['seed'],drop_last=False)
    loader=DataLoader(data,batch_size=1,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
        persistent_workers=True,multiprocessing_context='spawn')
    assert len(loader)==(48 if smoke else 192)
    end_epoch=start_epoch+2 if smoke else cfg['epochs'];begin=time.time()
    for epoch in range(start_epoch+1,end_epoch+1):
        net.train();data.epoch=epoch;sampler.set_epoch(epoch);start=time.time();loss_sum=torch.zeros((),device=dev)
        optimizer.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            x,y,g=to_device(batch,dev)
            with torch.autocast('cuda'):
                pred=model(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
            assert bool(torch.isfinite(loss)),(name,epoch,micro)
            scaler.scale(loss/8).backward();loss_sum+=loss.detach()
            if (micro+1)%8==0:
                old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();skips+=int(scaler.get_scale()<old_scale);step+=1
                optimizer.zero_grad(set_to_none=True)
            del batch,x,y,g,pred,loss
        lr=scheduler.get_last_lr()[0];scheduler.step();mean=float(loss_sum)/len(loader)
        assert math.isfinite(mean) and all(bool(torch.isfinite(p).all()) for p in net.parameters())
        updates=sorted({int(s['step']) for s in optimizer.state.values() if 'step' in s})
        assert all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor))
        digest=state_hash(net)
        if smoke and epoch==end_epoch:assert digest!=start_digest and min(updates)>start_updates
        if not smoke and epoch>=10:assert min(updates)>=.9*step,'Excessive AMP skips'
        reserve();cp=result/'checkpoints'/f'epoch-{epoch:04d}.pth'
        checkpoint(cp,dict(epoch=epoch,step=step,model_state=net.state_dict(),config=cfg,model_sha256=digest,
            initial_sha256=initial,official_initialization=net.initialization))
        rank=dict(rank=0,pid=os.getpid(),sha256=digest,updates=updates,amp_skips=skips,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),gpu_name=torch.cuda.get_device_name(0))
        if smoke or epoch==start_epoch+1 or epoch%10==0 or epoch==end_epoch:
            checkpoint(result/'checkpoints'/f'epoch-{epoch:04d}.training.pth',dict(epoch=epoch,step=step,
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),ranks=[rank],checkpoint=record(cp)))
        row=dict(stage='complete' if epoch==end_epoch else 'training',name=name,epoch=epoch,total_epochs=cfg['epochs'],
            step=step,steps_per_epoch=len(loader)//8,microsteps_per_epoch=len(loader),train_loss=mean,lr=lr,
            next_lr=scheduler.get_last_lr()[0],model_sha256=digest,optimizer_updates=updates,amp_skips=skips,
            amp_scale=scaler.get_scale(),elapsed_seconds=time.time()-start,total_seconds=prior_seconds+time.time()-begin,
            unix=time.time(),checkpoint=str(cp),checkpoint_writer_rank=0,world_size=1,global_pair_batch=8,
            gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            resumed_from_epoch=start_epoch,ranks=[{k:v for k,v in rank.items() if not k.endswith('_rng')}])
        with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        write(result/'status.json',row);print('EPOCH',json.dumps(row),flush=True)
        if epoch==start_epoch+1:faulthandler.cancel_dump_traceback_later()

if __name__=='__main__':main(sys.argv[1],smoke='--smoke' in sys.argv)
