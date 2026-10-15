"""Single GPU per model, full-frame effective batch8, official RT numerics."""
from pt_common import *
import argparse,faulthandler
from torch.utils.data import DataLoader,DistributedSampler
def checkpoint(path,obj):
    assert not path.exists(),f'Checkpoint overwrite refused: {path}'
    temp=path.with_suffix('.tmp');torch.save(obj,temp);temp.replace(path)

def main(kind,smoke=False,resume=None):
    faulthandler.enable();configure_gpu(0 if kind=='pa' else 1);torch.set_num_threads(4);verify_sources()
    assert torch.cuda.device_count()==1
    cfg=read(ROOT/'config'/f'{kind}-pt.json')
    if not smoke:
        gate=read(ROOT/'audits/ready-to-train.json');assert gate['complete']
        assert gate['source_snapshot_sha256']==sha(ROOT/'source-snapshot.json')
        assert gate['data_sha256']==sha(ROOT/'dataset_manifest.json')
    from util import init_device
    dev=init_device(argparse.Namespace(device='cuda',deterministic=False),id=0)
    net=model(kind).to(dev);initial=official.state_hash(net)
    assert all(p.requires_grad for p in net.parameters())
    result=ROOT/('smoke' if smoke else 'formal')/(kind+'-pt')
    start_epoch=0;step=0;skips=0;saved=None
    if resume:
        assert not smoke
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        assert saved['config']==cfg and saved['initial_sha256']==initial
        assert saved['source_snapshot_sha256']==sha(ROOT/'source-snapshot.json')
        net.load_state_dict(saved['model_state'],strict=True)
        start_epoch=saved['epoch'];step=saved['step'];skips=saved['amp_skips']
    else:
        assert not result.exists(),f'Refusing to overwrite {result}'
        (result/'checkpoints').mkdir(parents=True);write(result/'config.json',cfg)
        checkpoint(result/'initial.pth',dict(model_state=net.state_dict(),initial_sha256=initial,initialization=net.initialization))
    write(result/'initialization.json',dict(official=net.initialization,initial_sha256=initial,python=sys.executable,
        torch=torch.__version__,core_import=official.__file__,network_import=sys.modules[net.network.__class__.__module__].__file__,
        gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(0),pid=os.getpid(),
        resume=resume,all_parameters_trainable=True,source_snapshot_sha256=sha(ROOT/'source-snapshot.json')))
    compiled=torch.compile(net,mode='default',dynamic=False)
    objective=torch.compile(official.official_loss().to(dev),mode='default',dynamic=False)
    optimizer=torch.optim.Adam(compiled.parameters(),lr=1)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=cfg['learning_rate_max'],total_steps=2000,
        pct_start=cfg['lr_warmup'],anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    scaler=torch.amp.GradScaler()
    if saved:
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        assert scheduler.last_epoch==step//24
    data=PTDataset(smoke)
    if smoke:data.samples=[data.samples[i%20] for i in range(48)]
    sampler=DistributedSampler(data,num_replicas=1,rank=0,shuffle=True,seed=cfg['seed'])
    loader=DataLoader(data,batch_size=1,sampler=sampler,num_workers=4,pin_memory=True,drop_last=True,
        persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=1)
    assert len(loader)==(48 if smoke else 960)
    epochs=2 if smoke else cfg['epochs'];begin=time.time();orientations=set();start_digest=official.state_hash(net)
    for epoch in range(start_epoch+1,epochs+1):
        reserve();net.train();data.epoch=epoch;sampler.set_epoch(epoch);start=time.time();total=torch.zeros((),device=dev)
        optimizer.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            x,y,g=official.to_device(batch,dev);orientations.add(tuple(x.shape[-2:]))
            with torch.autocast('cuda'):
                pred=compiled(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
            assert bool(torch.isfinite(loss)),(kind,epoch,micro)
            scaler.scale(loss/8).backward();total+=loss.detach()
            if (micro+1)%8==0:
                scale=scaler.get_scale();scaler.step(optimizer);scaler.update();skips+=int(scaler.get_scale()<scale);step+=1
                optimizer.zero_grad(set_to_none=True)
                if step%24==0:scheduler.step()
            del x,y,g,pred,loss,batch
        assert all(bool(torch.isfinite(p).all()) for p in net.parameters())
        updates=sorted({int(s['step']) for s in optimizer.state.values() if 'step' in s})
        assert updates and all(bool(torch.isfinite(v).all()) for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor))
        if epoch>=2:assert min(updates)>=.9*step,('Excessive AMP skips',updates,step)
        digest=official.state_hash(net)
        if smoke and epoch==epochs:assert digest!=start_digest and len(orientations)==2 and min(updates)>0
        cp=result/'checkpoints'/f'epoch-{epoch:04d}.pth'
        checkpoint(cp,dict(epoch=epoch,step=step,config=cfg,model_state=net.state_dict(),model_sha256=digest,
            initial_sha256=initial,official_initialization=net.initialization))
        checkpoint(result/'checkpoints'/f'epoch-{epoch:04d}.training.pth',dict(epoch=epoch,step=step,config=cfg,
            model_state=net.state_dict(),initial_sha256=initial,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),amp_skips=skips,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            source_snapshot_sha256=sha(ROOT/'source-snapshot.json')))
        row=dict(stage='complete' if epoch==epochs else 'training',epoch=epoch,total_epochs=epochs,kind=kind,step=step,
            optimizer_updates=updates,amp_skips=skips,amp_scale=scaler.get_scale(),train_loss=float(total)/len(loader),
            lr=scheduler.get_last_lr()[0],scheduler_ticks=scheduler.last_epoch,seconds=time.time()-start,total_seconds=time.time()-begin,
            checkpoint=record(cp),model_sha256=digest,gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),
            unix=time.time(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,global_pair_batch=8)
        write(result/'status.json',row)
        with (result/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('EPOCH',json.dumps(row),flush=True)
    if smoke:write(ROOT/'audits'/f'smoke-{kind}.json',dict(complete=True,status=row,full_frame_orientations=list(orientations),initialization=net.initialization))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['pa','mono-ft']);p.add_argument('--smoke',action='store_true');p.add_argument('--resume');a=p.parse_args();main(a.kind,a.smoke,a.resume)
