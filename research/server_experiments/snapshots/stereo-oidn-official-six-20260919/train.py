"""Paired adapter to official Adam/OneCycle/AMP/loss. No validation/test access."""
import time,datetime,traceback,fcntl,contextlib,faulthandler
from core import *
import torch.distributed as dist
from torch.utils.data import DataLoader,DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

def checkpoint(path,obj):
    assert not path.exists(),f'Checkpoint overwrite refused: {path}'
    temp=path.with_suffix('.tmp');torch.save(obj,temp);temp.replace(path)

def check_source(approval=False):
    p=read(ROOT/'plan.json')
    assert sha(SOURCE)==p['source']['sha256'] and sha(WEIGHT)==WEIGHT_SHA
    for rel,h in p['upstream'].items():assert sha(ROOT/rel)==h,rel
    if approval:
        a=read(ROOT/'audits/approved.json');assert a['complete']
        for rel,h in a['code'].items():assert sha(ROOT/rel)==h,rel
        assert sha(ROOT/'audits/preprocessing.json')==a['preprocessing_sha256']
    return p

def train(name,smoke=False):
    faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
    torch.set_num_threads(4)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
    from util import init_device
    device=init_device(argparse.Namespace(device='cuda',deterministic=False),id=local)
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=20))
    config=read(ROOT/'config'/(name+'.json'));check_source(not smoke)
    kind=config['kind'];reuse=config['reuse'];epochs=2 if smoke else config['epochs']
    # Short smoke follows the first two epochs of the SAME 2000-epoch schedule.
    result=ROOT/('smoke' if smoke else 'results')/name
    if rank==0:
        reserve();assert not result.exists(),f'Existing output: {result}'
        result.mkdir(parents=True);(result/'checkpoints').mkdir();write(result/'config.json',config)
        paths=[ROOT/'core.py',ROOT/'train.py',ROOT/'config'/(name+'.json')]+list((ROOT/'code/stereo_oidn').glob('*.py'))+list((ROOT/'upstream/training').glob('*.py'))
        write(result/'source.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
    dist.barrier()
    torch.manual_seed(config['seed']+rank)
    net=PairNetwork(kind).to(device)
    initial=state_hash(net)
    write(result/f'initialization-rank{rank}.json',dict(initial_sha256=initial,official=net.initialization,
        gpu=str(device),gpu_name=torch.cuda.get_device_name(local),pid=os.getpid(),
        parameters=sum(p.numel() for p in net.parameters()),requires_grad=all(p.requires_grad for p in net.parameters()),
        python=sys.executable,torch=torch.__version__))
    if rank==0:checkpoint(result/'initial.pth',dict(model_state=net.state_dict(),config=config,sha256=initial))
    # Applied to the identical adapter/model call for all six experiments.
    model=torch.compile(net,mode=config['compile'],dynamic=False) if config['compile'] else net
    model=DDP(model,device_ids=[local])
    objective=official_loss().to(device)
    if config['compile']:objective=torch.compile(objective,mode=config['compile'],dynamic=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=config['learning_rate_max'],
        total_steps=config['epochs'],pct_start=config['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler()
    data=PairedDataset(reuse,smoke)
    sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,seed=config['seed'],drop_last=False)
    # Shared epoch plus deterministic augmentation preserves persistent workers.
    micro=config['micro_pair_batch'];accum=config['gradient_accumulation']
    assert micro*accum*world==config['global_pair_batch']==8
    loader=DataLoader(data,batch_size=micro,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
        persistent_workers=True,multiprocessing_context='spawn')
    assert len(loader)==(6 if smoke else 24)*accum
    total_start=time.time();step=0;skips=0
    for epoch in range(1,epochs+1):
        net.train();data.epoch=epoch;sampler.set_epoch(epoch);loss_sum=torch.zeros((),device=device);start=time.time()
        optimizer.zero_grad(set_to_none=True)
        for micro_index,batch in enumerate(loader):
            if config['compile'] in {'reduce-overhead','max-autotune'}:torch.compiler.cudagraph_mark_step_begin()
            x,y,g=to_device(batch,device)
            update=(micro_index+1)%accum==0
            with contextlib.nullcontext() if update else model.no_sync():
                with torch.autocast('cuda',enabled=True):
                    pred=model(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
                if not bool(torch.isfinite(loss)):raise RuntimeError(f'nonfinite loss {name} {epoch} {step}')
                scaler.scale(loss/accum).backward()
            loss_sum+=loss.detach()
            if update:
                old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
                skipped=scaler.get_scale()<old_scale;skips+=int(skipped);step+=1
                optimizer.zero_grad(set_to_none=True)
                if smoke:print('SMOKE_STEP',name,rank,epoch,float(loss.detach()),'amp_skip',skipped,flush=True)
            del pred,loss,x,y,g,batch
            if smoke and epoch==1 and micro_index<4:print('SMOKE_MICRO',name,rank,micro_index,time.time()-start,flush=True)
        lr=scheduler.get_last_lr()[0];scheduler.step()
        dist.all_reduce(loss_sum);mean=float(loss_sum)/(len(loader)*world)
        assert math.isfinite(mean)
        assert all(bool(torch.isfinite(p).all()) for p in net.parameters())
        digest=state_hash(net)
        update_counts=sorted({int(s['step']) for s in optimizer.state.values() if 'step' in s})
        assert all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor))
        ranks=[None]*world
        dist.all_gather_object(ranks,dict(rank=rank,pid=os.getpid(),sha256=digest,updates=update_counts,amp_skips=skips,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),gpu_name=torch.cuda.get_device_name(local)))
        assert len({r['sha256'] for r in ranks})==1,'DDP replicas diverged'
        assert len({tuple(r['updates']) for r in ranks})==1,'DDP update counts diverged'
        if smoke and epoch==epochs:assert digest!=initial and update_counts and min(update_counts)>0,'No update in smoke'
        if not smoke and epoch>=10:assert update_counts and min(update_counts)>=.9*step,'Too many AMP skips'
        if rank==0:
            reserve();path=result/'checkpoints'/f'epoch-{epoch:04d}.pth'
            checkpoint(path,dict(epoch=epoch,step=step,model_state=net.state_dict(),config=config,
                model_sha256=digest,initial_sha256=initial,official_initialization=net.initialization))
            # Save full state at fixed intervals, plus first/final and each smoke epoch.
            if smoke or epoch==1 or epoch%10==0 or epoch==epochs:
                checkpoint(result/'checkpoints'/f'epoch-{epoch:04d}.training.pth',dict(epoch=epoch,step=step,
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),ranks=ranks,
                    checkpoint=record(path)))
            row=dict(stage='complete' if epoch==epochs else 'training',epoch=epoch,total_epochs=epochs,
                name=name,step=step,steps_per_epoch=len(loader)//accum,microsteps_per_epoch=len(loader),train_loss=mean,lr=lr,next_lr=scheduler.get_last_lr()[0],
                model_sha256=digest,optimizer_updates=update_counts,amp_skips=skips,amp_scale=scaler.get_scale(),
                elapsed_seconds=time.time()-start,total_seconds=time.time()-total_start,unix=time.time(),
                checkpoint=str(path),checkpoint_writer_rank=0,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                ranks=[{k:v for k,v in r.items() if not k.endswith('_rng')} for r in ranks])
            with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            write(result/'status.json',row);print('EPOCH',json.dumps(row),flush=True)
        dist.barrier()
        if epoch==1:faulthandler.cancel_dump_traceback_later()
    dist.destroy_process_group()

if __name__=='__main__':
    train(sys.argv[1],smoke='--smoke' in sys.argv)
