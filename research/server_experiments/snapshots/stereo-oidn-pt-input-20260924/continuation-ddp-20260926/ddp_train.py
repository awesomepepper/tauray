"""Resume Mono-FT PT: two ranks, micro1 x accumulation4 x world2 =8 pairs."""
import sys,os,time,json,datetime,contextlib,argparse,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pt_common import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler,Subset

def checkpoint(path,obj):
    assert not path.exists(),path
    q=path.with_suffix('.tmp');torch.save(obj,q);q.replace(path)
def equivalent(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b
def verify():
    verify_sources()
    for rel,h in read(HERE/'training-source.json')['files'].items():assert sha(HERE/rel)==h,rel
def main(smoke=False,resume=None):
    torch.set_num_threads(4);verify();rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==2 and torch.cuda.device_count()==2
    from util import init_device
    dev=init_device(argparse.Namespace(device='cuda',deterministic=False),id=local)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=15))
    base_cfg=read(ROOT/'config/mono-ft-pt.json');cfg=read(HERE/'execution.json')
    initial_resume=read(HERE/'resume-source.json');cp=Path(resume or initial_resume['path'])
    if not resume:assert sha(cp)==initial_resume['sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    # Adam's CPU step tensors may be retained by reference when loading state;
    # snapshot scalar counts before optimizer updates mutate them in-place.
    initial_updates=min(int(v['step']) for v in saved['optimizer']['state'].values())
    assert saved['source_snapshot_sha256']==sha(ROOT/'source-snapshot.json')
    assert saved['config']==(cfg if resume else base_cfg)
    if resume:assert saved['continuation_snapshot_sha256']==sha(HERE/'training-source.json')
    net=model('mono-ft').to(dev);initial=official.state_hash(net);assert initial==saved['initial_sha256']
    net.load_state_dict(saved['model_state'],strict=True);start_digest=official.state_hash(net)
    start_epoch=int(saved['epoch']);step=int(saved['step']);assert step==start_epoch*120
    skips=int(saved['amp_skips']);assert all(p.requires_grad for p in net.parameters())
    result=HERE/('smoke' if smoke else 'formal')/'mono-ft-pt'
    if rank==0:
        if not resume:
            assert not result.exists(),result
            (result/'checkpoints').mkdir(parents=True);write(result/'config.json',cfg)
        else:assert result.exists()
    dist.barrier()
    compiled=DDP(torch.compile(net,mode='default',dynamic=False),device_ids=[local])
    loss_fn=torch.compile(official.official_loss().to(dev),mode='default',dynamic=False)
    optimizer=torch.optim.Adam(compiled.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],total_steps=2000,
        pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler();optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
    assert equivalent(optimizer.state_dict(),saved['optimizer']) and equivalent(scheduler.state_dict(),saved['scheduler']) and equivalent(scaler.state_dict(),saved['scaler'])
    assert scheduler.last_epoch==step//24 and scheduler.get_last_lr()==[p['lr'] for p in optimizer.param_groups]
    rng=saved['ranks'][rank] if resume else saved
    torch.set_rng_state(rng['cpu_rng']);torch.cuda.set_rng_state(rng['cuda_rng'],dev)
    assert torch.equal(torch.get_rng_state(),rng['cpu_rng']) and torch.equal(torch.cuda.get_rng_state(dev),rng['cuda_rng'])
    write(result/f'restore-rank{rank}.json',dict(complete=True,rank=rank,pid=os.getpid(),device=local,gpu_uuid=GPUS[local],
        restored_epoch=start_epoch,restored_step=step,model_sha256=start_digest,optimizer_exact=True,scheduler_exact=True,
        scaler_exact=True,rng_exact=True,rng_mapping='original single-rank states copied to both ranks; augmentations are per-sample deterministic',
        world_size_before=2 if resume else 1,world_size_after=2,bitwise_single_gpu_equivalence_claimed=False,
        python=sys.executable,core_import=official.__file__,resume=record(cp),lr=scheduler.get_last_lr()))
    data=PTDataset();train_data=Subset(data,list(range(48))) if smoke else data
    sampler=DistributedSampler(train_data,num_replicas=2,rank=rank,shuffle=True,seed=cfg['seed'],drop_last=False)
    samplers=[DistributedSampler(train_data,num_replicas=2,rank=i,shuffle=True,seed=cfg['seed']) for i in range(2)]
    single=DistributedSampler(train_data,num_replicas=1,rank=0,shuffle=True,seed=cfg['seed'])
    for obj in samplers+[single]:obj.set_epoch(start_epoch+1)
    assert [i for pair in zip(*[list(s) for s in samplers]) for i in pair]==list(single)
    loader=DataLoader(train_data,batch_size=1,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
        persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=1)
    assert len(loader)==(24 if smoke else 480)
    last=start_epoch+2 if smoke else 400;begin=time.time();stop=[False]
    signal.signal(signal.SIGUSR1,lambda *_:stop.__setitem__(0,True))
    for epoch in range(start_epoch+1,last+1):
        net.train();data.epoch=epoch;sampler.set_epoch(epoch);start=time.time();total=torch.zeros((),device=dev)
        optimizer.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            x,y,g=official.to_device(batch,dev);update=(micro+1)%4==0
            with contextlib.nullcontext() if update else compiled.no_sync():
                with torch.autocast('cuda'):
                    pred=compiled(x,g);loss=loss_fn(pred.flatten(0,1),y.flatten(0,1))
                assert bool(torch.isfinite(loss)),(rank,epoch,micro)
                scaler.scale(loss/4).backward()
            total+=loss.detach()
            if update:
                scale=scaler.get_scale();scaler.step(optimizer);scaler.update();skips+=int(scaler.get_scale()<scale);step+=1
                optimizer.zero_grad(set_to_none=True)
                if step%24==0:scheduler.step()
            del x,y,g,pred,loss,batch
        dist.all_reduce(total);mean=float(total)/(len(loader)*2)
        assert math.isfinite(mean) and all(bool(torch.isfinite(p).all()) for p in net.parameters())
        assert all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor))
        updates=sorted({int(s['step']) for s in optimizer.state.values()});assert len(optimizer.state)==32
        digest=official.state_hash(net);ranks=[None]*2
        mine=dict(rank=rank,pid=os.getpid(),model_sha256=digest,optimizer_updates=updates,amp_skips=skips,scale=scaler.get_scale(),
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(dev),gpu_uuid=GPUS[local])
        dist.all_gather_object(ranks,mine)
        assert ranks[0]['model_sha256']==ranks[1]['model_sha256'] and ranks[0]['optimizer_updates']==ranks[1]['optimizer_updates']
        assert ranks[0]['amp_skips']==ranks[1]['amp_skips'] and ranks[0]['scale']==ranks[1]['scale']
        assert min(updates)>=.9*step
        if smoke:assert digest!=start_digest and min(updates)>initial_updates
        wants_stop=torch.tensor(int(stop[0] or (HERE/'PAUSE_AFTER_EPOCH').exists()),device=dev);dist.all_reduce(wants_stop,op=dist.ReduceOp.MAX)
        if rank==0:
            reserve();out=result/'checkpoints'/f'epoch-{epoch:04d}.pth'
            checkpoint(out,dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),model_sha256=digest,initial_sha256=initial))
            full=result/'checkpoints'/f'epoch-{epoch:04d}.training.pth'
            checkpoint(full,dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),initial_sha256=initial,
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),amp_skips=skips,ranks=ranks,
                source_snapshot_sha256=sha(ROOT/'source-snapshot.json'),continuation_snapshot_sha256=sha(HERE/'training-source.json')))
            row=dict(stage='paused' if wants_stop.item() else ('complete' if epoch==last else 'training'),kind='mono-ft',
                epoch=epoch,total_epochs=400,step=step,optimizer_updates=updates,amp_skips=skips,train_loss=mean,
                seconds=time.time()-start,total_seconds=time.time()-begin,lr=scheduler.get_last_lr()[0],scheduler_ticks=scheduler.last_epoch,
                checkpoint=record(out),training_checkpoint=record(full),model_sha256=digest,world_size=2,global_pair_batch=8,
                micro_pair_batch=1,gradient_accumulation=4,checkpoint_writer_rank=0,
                ranks=[{k:v for k,v in r.items() if not k.endswith('_rng')} for r in ranks],unix=time.time())
            write(result/'status.json',row)
            with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('EPOCH',json.dumps(row),flush=True)
        dist.barrier()
        if wants_stop.item():break
    if rank==0 and smoke:write(HERE/'smoke-approved.json',dict(complete=True,status=row,source=record(HERE/'training-source.json')))
    dist.destroy_process_group()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume');a=p.parse_args();main(a.smoke,a.resume)
