"""Two-rank SCF training; global batch8 pairs, one atomic checkpoint writer."""
from common import *
import datetime,contextlib,fcntl,traceback
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--end',type=int,default=2)
    parser.add_argument('--stop-after',type=int,help='Epoch boundary pause; does not change the full learning-rate schedule')
    args=parser.parse_args();torch.set_num_threads(4)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    torch.backends.cudnn.benchmark=True
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=20))
    cfg=read(OUT/'config/scf-h4-local-residual-off.json');assert cfg['global_pair_batch']==8 and cfg['gradient_accumulation']==4
    assert cfg['reuse']=='off' and cfg['world_size']==2 and cfg['epochs']==2000
    if not args.smoke:source_audit()
    result=OUT/('smoke' if args.smoke else 'results')/'scf-h4-local-residual-off'
    stamp=[str(time.time_ns()) if rank==0 else None];dist.broadcast_object_list(stamp,0)
    attempt=result/'attempts'/stamp[0]
    if rank==0:
        result.mkdir(parents=True,exist_ok=True)
        lock=(result/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempt.mkdir(parents=True);write(attempt/'config.json',cfg)
    dist.barrier()
    net=Pair().to(device);initial=state_hash(net)
    saved=torch.load(result/'latest.training.pth',map_location='cpu',weights_only=True) if (result/'latest.training.pth').exists() else None
    epoch0=0;step=0;skips=0;prior=0.
    if saved:
        assert saved['config']==cfg and saved['smoke']==args.smoke and saved['initial_sha256']==initial
        assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
        net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==saved['model_sha256']
        epoch0=saved['epoch'];step=saved['step'];skips=saved['amp_skips'];prior=saved['total_seconds']
    model=torch.compile(net,mode=cfg['compile'],dynamic=False) if cfg['compile'] else net
    model=DDP(model,device_ids=[local],broadcast_buffers=False)
    objective=base.official_loss().to(device)
    if cfg['compile']:objective=torch.compile(objective,mode=cfg['compile'],dynamic=False)
    optimizer=torch.optim.Adam(net.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],total_steps=cfg['epochs'],
        pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler(init_scale=32. if args.smoke else 65536.)
    if saved:
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        assert equal(optimizer.state_dict(),saved['optimizer']) and equal(scheduler.state_dict(),saved['scheduler']) and equal(scaler.state_dict(),saved['scaler'])
        torch.set_rng_state(saved['ranks'][rank]['cpu_rng']);torch.cuda.set_rng_state(saved['ranks'][rank]['cuda_rng'],device)
        if rank==0:write(attempt/'resume.json',dict(epoch=epoch0,own_scf_only=True,optimizer_scheduler_scaler_exact=True,ranks_rng_restored=2))
    write(attempt/f'initialization-rank{rank}.json',dict(initial_sha256=initial,official=net.initialization,
        gpu=str(device),gpu_name=torch.cuda.get_device_name(local),pid=os.getpid(),resumed_epoch=epoch0,python=sys.executable,
        torch=torch.__version__,imported_code=str(Path(sys.modules['stereo_oidn.scf_h4_localskip_model'].__file__)),all_trainable=all(p.requires_grad for p in net.parameters())))
    data=Dataset(args.smoke);sampler=DistributedSampler(data,num_replicas=2,rank=rank,shuffle=True,seed=cfg['seed'])
    loader=DataLoader(data,batch_size=1,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
                      persistent_workers=True,multiprocessing_context='spawn')
    assert len(loader)==(4 if args.smoke else 96)
    end=args.end if args.smoke else cfg['epochs'];begin=time.time()
    stop=end if args.stop_after is None else args.stop_after
    assert 0<stop<=end and epoch0<=stop,(epoch0,stop,end)
    final_stage='complete' if stop==end else 'paused_for_evaluation'
    if saved and epoch0==stop:
        if rank==0:
            cp=Path(saved['checkpoint']['path']);assert sha(cp)==saved['checkpoint']['sha256']
            full=cp.with_name(f'epoch-{epoch0:04d}.training.pth')
            if not full.exists():save(full,saved)
            row=dict(stage=final_stage,epoch=epoch0,total_epochs=end,checkpoint=str(cp),checkpoint_sha256=sha(cp),model_sha256=saved['model_sha256'])
            write(result/'milestones'/f'epoch-{epoch0:04d}.json',dict(**row,training_checkpoint=record(full)))
            write(result/'status.json',row)
        dist.destroy_process_group();return
    for epoch in range(epoch0+1,stop+1):
        data.epoch=epoch;sampler.set_epoch(epoch);net.train();total=torch.zeros((),device=device);start=time.time()
        optimizer.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            x,y,g=to_device(batch,device);update=(micro+1)%4==0
            with contextlib.nullcontext() if update else model.no_sync():
                with torch.autocast('cuda'):
                    pred=model(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
                assert bool(torch.isfinite(loss)),('nonfinite loss',rank,epoch,micro)
                scaler.scale(loss/4).backward()
            total+=loss.detach()
            if update:
                old=scaler.get_scale();scaler.step(optimizer);scaler.update();skips+=int(scaler.get_scale()<old);step+=1
                optimizer.zero_grad(set_to_none=True)
            if args.smoke:print('SMOKE',rank,epoch,micro+1,'loss',float(loss.detach()),'seconds',time.time()-start,flush=True)
            del pred,loss,x,y,g,batch
        lr=scheduler.get_last_lr()[0];scheduler.step();dist.all_reduce(total);mean=float(total)/(len(loader)*2)
        assert math.isfinite(mean) and all(bool(torch.isfinite(p).all()) for p in net.parameters())
        assert all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))
        updates=sorted({int(s['step']) for s in optimizer.state.values() if 'step' in s})
        digest=state_hash(net);ranks=[None]*2
        dist.all_gather_object(ranks,dict(rank=rank,pid=os.getpid(),model_sha256=digest,updates=updates,amp_skips=skips,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),peak_gib=torch.cuda.max_memory_allocated(device)/2**30))
        assert len({r['model_sha256'] for r in ranks})==1 and len({tuple(r['updates']) for r in ranks})==1 and len({r['amp_skips'] for r in ranks})==1
        if args.smoke:assert updates and min(updates)>0 and skips==0 and digest!=initial
        if not args.smoke and epoch>=10:assert updates and min(updates)>=.9*step
        if rank==0:
            assert shutil.disk_usage(OUT).free>45*1024**3
            cp=attempt/'checkpoints'/f'epoch-{epoch:04d}.pth'
            weights=dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),model_sha256=digest,initial_sha256=initial,smoke=args.smoke)
            save(cp,weights)
            state=dict(**weights,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                       ranks=ranks,amp_skips=skips,total_seconds=prior+time.time()-begin,checkpoint=record(cp))
            save(result/'latest.training.pth',state)
            if epoch%10==0 or epoch==stop or args.smoke:save(attempt/'checkpoints'/f'epoch-{epoch:04d}.training.pth',state)
            row=dict(stage=final_stage if epoch==stop else 'training',name='scf-h4-local-residual-off',epoch=epoch,total_epochs=end,step=step,
                train_loss=mean,lr=lr,seconds_per_epoch=time.time()-start,total_seconds=state['total_seconds'],unix=time.time(),
                checkpoint=str(cp),checkpoint_sha256=sha(cp),model_sha256=digest,checkpoint_writer_rank=0,
                world_size=2,global_pair_batch=8,optimizer_updates=updates,amp_skips=skips,
                ranks=[{k:v for k,v in r.items() if not k.endswith('_rng')} for r in ranks])
            with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            if epoch==stop:
                full=attempt/'checkpoints'/f'epoch-{epoch:04d}.training.pth'
                write(result/'milestones'/f'epoch-{epoch:04d}.json',dict(**row,training_checkpoint=record(full)))
            write(result/'status.json',row);print('EPOCH',json.dumps(row),flush=True)
        dist.barrier()
        should_pause=[bool((OUT.parent/'PAUSE_AFTER_EPOCH').exists()) if rank==0 else None]
        dist.broadcast_object_list(should_pause,0)
        if should_pause[0] and not args.smoke:
            if rank==0:write(result/'paused.json',dict(epoch=epoch,checkpoint=record(result/'latest.training.pth'),unix=time.time()))
            break
    dist.destroy_process_group()
if __name__=='__main__':main()
