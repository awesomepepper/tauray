from common import *
import fcntl,traceback
from torch.utils.data import DataLoader,DistributedSampler

def equivalent(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b

def main(name,smoke=False):
    torch.set_num_threads(4)
    if not smoke:audit()
    cfg=read(OUT/'config'/f'{name}.json');assert cfg['global_pair_batch']==8 and cfg['gradient_accumulation']==8
    result=OUT/('smoke' if smoke else 'results')/name;result.mkdir(parents=True,exist_ok=True)
    lock=(result/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not smoke and (result/'status.json').exists() and read(result/'status.json')['stage']=='complete':return
    attempt=result/'attempts'/f'{time.time_ns()}';attempt.mkdir(parents=True)
    write(attempt/'config.json',cfg)
    from util import init_device
    dev=init_device(argparse.Namespace(device='cuda',deterministic=False),id=0)
    assert torch.cuda.device_count()==1
    net=Pair(cfg['kind']).to(dev);initial=state_hash(net)
    saved=torch.load(result/'latest.training.pth',map_location='cpu',weights_only=True) if (result/'latest.training.pth').exists() else None
    epoch0=0;step=0;skips=0;prior_seconds=0
    if saved:
        assert saved['config']==cfg and saved['initial_sha256']==initial and saved['smoke']==smoke
        net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==saved['model_sha256']
        assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
        epoch0=saved['epoch'];step=saved['step'];skips=saved['amp_skips'];prior_seconds=saved['total_seconds']
    mode=cfg['compile'];model=torch.compile(net,mode=mode,dynamic=False) if mode else net
    objective=official_loss().to(dev)
    if mode:objective=torch.compile(objective,mode=mode,dynamic=False)
    opt=torch.optim.Adam(net.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['learning_rate_max'],total_steps=cfg['scheduler_points'],
        pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler(init_scale=32. if smoke else 65536.)
    if saved:
        opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        assert equivalent(opt.state_dict(),saved['optimizer']) and equivalent(scheduler.state_dict(),saved['scheduler']) and equivalent(scaler.state_dict(),saved['scaler'])
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng'],dev)
        assert torch.equal(torch.get_rng_state(),saved['cpu_rng']) and torch.equal(torch.cuda.get_rng_state(dev),saved['cuda_rng'])
        write(attempt/'resume.json',dict(epoch=epoch0,step=step,optimizer_scheduler_scaler_exact=True,rng_exact=True,own_model_only=True))
    write(attempt/'initialization.json',dict(initial_sha256=initial,official=net.initialization,python=sys.executable,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(0),torch=torch.__version__,pid=os.getpid(),
        resumed_epoch=epoch0,source=record(OUT/'code'/('warp_concat.py' if cfg['kind']=='wc' else 'direct_concat.py')),parameters=sum(p.numel() for p in net.parameters())))
    data=Dataset(cfg['kind'],smoke=smoke)
    sampler=DistributedSampler(data,num_replicas=1,rank=0,shuffle=True,seed=cfg['seed'],drop_last=False)
    loader=DataLoader(data,batch_size=1,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
        persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=1)
    assert len(loader)==(8 if smoke else 960)
    begin=time.time();end=epoch0+2 if smoke else cfg['epochs']
    write(result/'status.json',dict(stage='starting',name=name,epoch=epoch0,total_epochs=cfg['epochs'],
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),attempt=str(attempt),unix=time.time()))
    for epoch in range(epoch0+1,end+1):
        net.train();data.epoch=epoch;sampler.set_epoch(epoch);start=time.time();total=torch.zeros((),device=dev)
        opt.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            x,y,g=to_device(batch,dev)
            with torch.autocast('cuda'):
                pred=model(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
            assert bool(torch.isfinite(loss)),('nonfinite loss',name,epoch,micro)
            scaler.scale(loss/8).backward();total+=loss.detach()
            if (micro+1)%8==0:
                oldscale=scaler.get_scale();scaler.step(opt);scaler.update();skips+=int(scaler.get_scale()<oldscale);step+=1;opt.zero_grad(set_to_none=True)
                if step%cfg['scheduler_interval_updates']==0:scheduler.step()
                if not smoke and step%30==0:
                    progress=dict(epoch=epoch,micro=micro+1,total_micro=len(loader),planned_step=step,
                        amp_skips=skips,lr=scheduler.get_last_lr()[0],elapsed_epoch_seconds=time.time()-start,
                        gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),unix=time.time())
                    write(result/'progress.json',progress);print('PROGRESS',json.dumps(progress),flush=True)
            del x,y,g,pred,loss,batch
            if smoke:print('SMOKE_MICRO',name,epoch,micro+1,'sec',time.time()-start,flush=True)
        lr=scheduler.get_last_lr()[0];mean=float(total)/len(loader)
        assert scheduler.last_epoch==step//cfg['scheduler_interval_updates']
        assert math.isfinite(mean) and all(bool(torch.isfinite(p).all()) for p in net.parameters())
        assert all(bool(torch.isfinite(v).all()) for s in opt.state.values() for v in s.values() if isinstance(v,torch.Tensor))
        updates=sorted({int(s['step']) for s in opt.state.values() if 'step' in s})
        if not smoke and epoch>=10:assert updates and min(updates)>=.9*step,'Excess AMP skips'
        if smoke:assert updates and min(updates)>0,'Smoke no optimizer update'
        new0=net.network.enc_conv0.weight[:,9:];new1=net.network.dec_conv1a.weight[:,73:]
        assert bool(torch.isfinite(new0).all() & torch.isfinite(new1).all())
        head_diff=float((net.network.dec_conv0.weight[:3]-net.network.dec_conv0.weight[3:]).detach().abs().max()) if cfg['kind']=='dc6' else None
        if smoke:
            assert skips==0 and state_hash(net)!=initial,'Smoke weights unchanged or AMP skipped'
            if cfg['kind']=='dc6':assert head_diff>0,'Independent RGB heads did not diverge'
            else:assert new0.count_nonzero()>0 and new1.count_nonzero()>0,'WC connections unchanged'
        assert shutil.disk_usage(OUT).free>45*1024**3
        digest=state_hash(net);cp=attempt/'checkpoints'/f'epoch-{epoch:04d}.pth'
        weights=dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),model_sha256=digest,initial_sha256=initial,smoke=smoke)
        save_atomic(cp,weights)
        elapsed=prior_seconds+time.time()-begin
        state=dict(**weights,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),amp_skips=skips,total_seconds=elapsed,checkpoint=record(cp))
        save_atomic(result/'latest.training.pth',state)
        if epoch%10==0 or epoch==end:save_atomic(attempt/'checkpoints'/f'epoch-{epoch:04d}.training.pth',state)
        row=dict(stage='complete' if epoch==end else 'training',name=name,epoch=epoch,total_epochs=cfg['epochs'],step=step,
            train_loss=mean,lr=lr,optimizer_updates=updates,amp_skips=skips,model_sha256=digest,checkpoint=str(cp),checkpoint_sha256=sha(cp),
            seconds_per_epoch=time.time()-start,total_seconds=elapsed,unix=time.time(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),
            global_pair_batch=8,world_size=1,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,attempt=str(attempt),
            source_weight_norm=float(new0.detach().norm()),skip_source_weight_norm=float(new1.detach().norm()),output_head_max_difference=head_diff)
        with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        write(result/'status.json',row);print('EPOCH',json.dumps(row),flush=True)
        if not smoke and epoch<end and (OUT/'PAUSED').exists():
            row.update(stage='paused_by_user');write(result/'status.json',row)
            print('PAUSED_AFTER_COMPLETE_EPOCH',epoch,flush=True);return

if __name__=='__main__':main(sys.argv[1],smoke='--smoke' in sys.argv)
