"""Fresh parent initialization; atomic epoch-boundary resumable training.

Three GPU ranks with rotating 3+3+2 accumulation, global8 pairs; full-state epoch resume.
"""
from common import *
from storage import relocate, write_with_fallback, SAVE_BYTES
from common import write as atomic_json, save as atomic_checkpoint

def write(path, value):
    return write_with_fallback(atomic_json, path, value)

def save(path, value):
    return write_with_fallback(atomic_checkpoint, path, value)

import contextlib,datetime,fcntl,shutil,signal
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler

def append_history(path, row):
    # Replace atomically so a short write cannot leave a partial JSON line.
    previous = path.read_bytes() if path.exists() else b''
    tmp = path.with_suffix('.jsonl.tmp')
    try:
        tmp.write_bytes(previous + (json.dumps(row, allow_nan=False) + '\n').encode())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--end',type=int,default=2)
    ap.add_argument('--stop-after',type=int);ap.add_argument('--allow-world-size-change',action='store_true')
    ap.add_argument('--result-dir',choices=['smoke','triple-smoke','migration-probe','results']);ap.add_argument('--probe-migration',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4)
    rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    assert world==3
    accum="rotating 3+3+2"
    gpu_ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(set(gpu_ids))==3
    cfg=read(RUN/'config.json');cfg.update(gpu_uuid=gpu_ids,world_size=world,gradient_accumulation=accum,per_rank_pair_batch=accum)
    if world!=read(RUN/'config.json')['world_size']:assert args.allow_world_size_change,'Explicit world-size migration required'
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if world>1:dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=20))
    source_audit()
    for path,h in read(RUN/'audits/triple-sources.json').items():
        assert sha(path)==h,path
    result=RUN/(args.result_dir or ('smoke' if args.smoke else 'results'))
    if args.probe_migration:
        assert not args.smoke and world==2 and args.allow_world_size_change and result.name=='migration-probe' and (result/'latest.training.pth').exists()
    elif not args.smoke:
        assert result.name=='results'
        gate=read(RUN/'audits/triple-validation.json');assert gate['complete'] and world in gate['world_sizes']
    else:assert result.name in ('smoke','triple-smoke')
    if rank==0:
        result.mkdir(exist_ok=True)
        lock=(RUN/(result.name+'.train.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    attempt=result/'attempts'/str(time.time_ns())
    if world>1:
        stamp=[str(attempt) if rank==0 else None];dist.broadcast_object_list(stamp,0);attempt=Path(stamp[0])
    if rank==0:attempt.mkdir(parents=True);write(attempt/'config.json',cfg)
    if world>1:dist.barrier()
    seed_all(cfg['seed']+rank)
    net=Pair().to(device);initial=state_hash(net)
    data=Dataset(args.smoke);sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,seed=cfg['seed'])
    loader_gen=torch.Generator().manual_seed(cfg['seed']+rank)
    loader=DataLoader(data,batch_size=1,sampler=sampler,num_workers=2,pin_memory=True,drop_last=True,persistent_workers=True,prefetch_factor=2,timeout=600,multiprocessing_context='spawn',generator=loader_gen)
    assert len(loader)==(48 if args.smoke else 960)//world
    optimizer=torch.optim.Adam(net.parameters(),lr=1,weight_decay=0)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],total_steps=cfg['scheduler_points'],pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler(init_scale=cfg['scaler_init'])
    objective=base.official_loss().to(device)
    epoch0=0;step=0;skips=0;successful=0;prior=0.
    saved=None
    if (result/'latest.training.pth').exists():
        saved=torch.load(result/'latest.training.pth',map_location='cpu',weights_only=True)
        assert saved['smoke']==args.smoke and saved['initial_sha256']==initial
        before_cfg=dict(saved['config']);after_cfg=dict(cfg)
        for key in ('world_size','gradient_accumulation','per_rank_pair_batch'):before_cfg.pop(key);after_cfg.pop(key)
        old_gpu_ids=before_cfg.pop('gpu_uuid')
        assert old_gpu_ids==after_cfg.pop('gpu_uuid')[:len(old_gpu_ids)]
        assert before_cfg==after_cfg,'Unexpected config change'
        old_world=saved['config']['world_size']
        assert old_world==world or args.allow_world_size_change
        assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
        net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==saved['model_sha256']
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        assert equal(optimizer.state_dict(),saved['optimizer']) and equal(scheduler.state_dict(),saved['scheduler']) and equal(scaler.state_dict(),saved['scaler'])
        if rank<len(saved['ranks']):
            restore_rng(saved['ranks'][rank],device);loader_gen.set_state(saved['ranks'][rank]['loader_rng'])
            assert equal(rng_state(device),{k:saved['ranks'][rank][k] for k in rng_state(device)})
        else:seed_all(cfg['seed']+rank+saved['epoch']*100000)
        epoch0=saved['epoch'];step=saved['step'];skips=saved['amp_skips'];successful=saved['successful_updates'];prior=saved['total_seconds']
        if rank==0:write(attempt/'resume.json',dict(epoch=epoch0,optimizer_scheduler_scaler_exact=True,existing_rank_rng_exact=True,old_world_size=old_world,new_world_size=world,bitwise_continuation_claim=False))
    model=DDP(net,device_ids=[local],broadcast_buffers=False) if world>1 else net
    write(attempt/f'initialization-rank{rank}.json',dict(initial_sha256=initial,initialization=net.initialization,pid=os.getpid(),gpu_uuid=gpu_ids[rank],gpu_name=torch.cuda.get_device_name(local),python=sys.executable,torch=torch.__version__,resumed_epoch=epoch0,world_size=world,imports={n:str(m.__file__) for n,m in sys.modules.items() if n.startswith('stereo_oidn') and getattr(m,'__file__',None)}))
    end=args.end if args.smoke else cfg['epochs'];stop=args.stop_after or end
    assert epoch0<stop<=end
    pause=[False]
    def request_pause(*_):pause[0]=True
    signal.signal(signal.SIGTERM,request_pause);signal.signal(signal.SIGINT,request_pause)
    begin=time.time();torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(epoch0+1,stop+1):
        data.epoch=epoch;sampler.set_epoch(epoch);net.train();total=torch.zeros((),device=device);start=time.time()
        optimizer.zero_grad(set_to_none=True);gradient_checks=[];orientations=set()
        for micro,batch in enumerate(loader):
            x,y,g=to_device(batch,device);global_position=micro*world+rank
            # DistributedSampler strides through one shared permutation. End the
            # local accumulation on this rank's last sample in the group of 8.
            update=(global_position+world)//8 != global_position//8
            orientations.add(tuple(x.shape[-2:]))
            with model.no_sync() if world>1 and not update else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    pred=model(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
                assert torch.isfinite(loss),('nonfinite loss',rank,epoch,micro)
                scaler.scale(loss*(world/8)).backward()
            total+=loss.detach()
            if update:
                scaler.unscale_(optimizer)
                checks={};before={}
                if args.smoke:
                    for name,p in net.named_parameters():
                        assert p.grad is not None and torch.isfinite(p.grad).all(),name
                        checks[name]=dict(grad_norm=float(p.grad.float().norm()),grad_nonzero=int(torch.count_nonzero(p.grad)))
                        before[name]=p.detach().clone()
                    # Native H1 encoder and unchanged RGB decoder must learn.
                    for name in cfg['required_gradient_parameters']:
                        assert checks[name]['grad_nonzero']>0,name
                old=scaler.get_scale();scaler.step(optimizer);scaler.update()
                skipped=int(scaler.get_scale()<old);skips+=skipped;step+=1;successful+=1-skipped
                if step%cfg['scheduler_interval_updates']==0:scheduler.step()
                assert scheduler.last_epoch==step//cfg['scheduler_interval_updates']
                if args.smoke:
                    assert not skipped,'AMP skipped smoke optimizer update'
                    for name,p in net.named_parameters():
                        checks[name]['updated']=bool((before[name]!=p).any())
                    for name in cfg['required_gradient_parameters']:
                        assert checks[name]['updated'],name
                    gradient_checks.append(checks)
                optimizer.zero_grad(set_to_none=True)
            if args.smoke or (micro+1)%16==0:
                print('MICRO',rank,epoch,micro+1,len(loader),'loss',float(loss.detach()),'successful_updates',successful,'amp_skips',skips,'seconds',round(time.time()-start,3),flush=True)
                if rank==0:write(result/'progress.json',dict(epoch=epoch,completed_micro=micro+1,total_micro=len(loader),successful_updates=successful,amp_skips=skips,seconds_in_epoch=time.time()-start,pid=os.getpid(),unix=time.time()))
            del pred,loss,x,y,g,batch
        lr=scheduler.get_last_lr()[0]
        assert step==epoch*(6 if args.smoke else cfg['updates_per_epoch'])
        if world>1:dist.all_reduce(total)
        mean=float(total)/(len(loader)*world)
        assert math.isfinite(mean) and all(bool(torch.isfinite(p).all()) for p in net.parameters())
        assert all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))
        updates=sorted({int(s['step']) for s in optimizer.state.values() if 'step' in s})
        assert updates==[successful]
        if args.smoke:assert orientations=={(1760,1680),(1680,1760)}
        if not args.smoke and epoch>=10:assert successful>=.9*step
        digest=state_hash(net)
        r=dict(rank=rank,pid=os.getpid(),model_sha256=digest,updates=updates,amp_skips=skips,**rng_state(device),loader_rng=loader_gen.get_state(),peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30)
        ranks=[r]
        if world>1:
            ranks=[None]*world;dist.all_gather_object(ranks,r)
            assert len({v['model_sha256'] for v in ranks})==1 and len({tuple(v['updates']) for v in ranks})==1
        if rank==0:
            if not args.smoke:relocate(SAVE_BYTES)
            cp=attempt/'checkpoints'/f'epoch-{epoch:04d}.pth'
            weights=dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),model_sha256=digest,initial_sha256=initial,smoke=args.smoke)
            save(cp,weights)
            state=dict(**weights,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),ranks=ranks,amp_skips=skips,successful_updates=successful,total_seconds=prior+time.time()-begin,checkpoint=record(cp))
            save(result/'latest.training.pth',state)
            if epoch%cfg['full_history_interval']==0 or epoch==stop or args.smoke:save(attempt/'checkpoints'/f'epoch-{epoch:04d}.training.pth',state)
            row=dict(stage='complete' if epoch==end else 'paused' if epoch==stop else 'training',epoch=epoch,total_epochs=end,step=step,successful_updates=successful,amp_skips=skips,train_loss=mean,lr=lr,next_lr=scheduler.get_last_lr()[0],loss_scale=scaler.get_scale(),scheduler_ticks=scheduler.last_epoch,seconds_per_epoch=time.time()-start,total_seconds=state['total_seconds'],unix=time.time(),checkpoint=str(cp),checkpoint_sha256=sha(cp),model_sha256=digest,checkpoint_writer_rank=0,world_size=world,global_pair_batch=8,gradient_accumulation=accum,full_frame_orientations=sorted(orientations),ranks=[{k:v for k,v in q.items() if not k.endswith('_rng')} for q in ranks])
            write_with_fallback(append_history, result/'history.jsonl', row)
            write(result/'status.json',row)

            print('EPOCH',json.dumps(row),flush=True)
        if args.smoke:write(attempt/f'gradients-rank{rank}-epoch-{epoch:04d}.json',gradient_checks)
        if world>1:dist.barrier()
        should_pause=pause[0] or (RUN/'PAUSE_AFTER_EPOCH').exists() or ((RUN/'AUTO_DUAL_AFTER_EPOCH').exists() and not args.smoke and not args.probe_migration)
        if world>1:
            flag=[should_pause if rank==0 else None];dist.broadcast_object_list(flag,0);should_pause=flag[0]
        if should_pause:
            if rank==0:
                write(result/'paused.json',dict(epoch=epoch,checkpoint=record(result/'latest.training.pth'),unix=time.time()))
                status=read(result/'status.json');status['stage']='complete' if epoch==end else 'paused';write(result/'status.json',status)
            break
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
