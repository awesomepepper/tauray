"""Both GPUs shard the same four fixed cohorts, no training or checkpoint selection."""
from common import *
import datetime,importlib.util,statistics
import torch.distributed as dist
def aggregate(rows):
    vals=[v for r in rows for v in r['metrics']]
    return dict(hdr_rmse=statistics.mean(v['hdr_rmse'] for v in vals),
                psnr=statistics.mean(v['psnr'] for v in vals),ssim=statistics.mean(v['ssim'] for v in vals),
                pairs=len(rows),eye_images=len(vals),median_forward_ms_pair=statistics.median(r['forward_ms_pair'] for r in rows))
def main():
    smoke='--smoke' in sys.argv;torch.set_num_threads(4)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==2
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.backends.cudnn.benchmark=True
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=20))
    if not smoke:source_audit()
    status=read(OUT/('smoke' if smoke else 'results')/'scf-on/status.json')
    assert status['stage']=='complete' and (smoke or status['epoch']==2000)
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['smoke']==smoke and saved['config']['reuse']=='on' and saved['config']['kind']=='scf'
    net=Pair();net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==status['model_sha256']
    net=net.to(device).half().eval()
    spec=importlib.util.spec_from_file_location('prior_scf_eval',BASE/'evaluation-20260923/evaluate.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    index=read(OUT/'geometry-index.json')['samples'];verified={};begin=time.time()
    dest=OUT/('eval-smoke' if smoke else 'evaluation')
    layers=('oldnoise',) if smoke else ('kitchen','oldnoise','newnoise','newpose')
    for layer in layers:
        mf,prior=cohort(layer);samples=read(mf)['samples'];samples=samples[:2] if smoke else samples
        directory=dest/layer;directory.mkdir(parents=True,exist_ok=True)
        if rank==0:
            protocol=dict(checkpoint=record(cp),manifest=record(mf),geometry_index=record(OUT/'geometry-index.json'),
                exposure='shared geometric-mean pair, noisy-only inference',metrics='official Hable display exposure1 + sRGB PSNR/SSIM; linear HDR RMSE',
                world_size=2,sharding='sample index modulo2; disjoint rank files',source=record(__file__))
            if (directory/'protocol.json').exists():assert read(directory/'protocol.json')==protocol
            else:write(directory/'protocol.json',protocol)
        dist.barrier()
        with torch.inference_mode():
            for i in range(rank,len(samples),2):
                s=samples[i];rp=directory/f'rank{rank}'/f'{i:03d}.json'
                if rp.exists():
                    r=read(rp);assert r['sample']==s['id'] and r['checkpoint_sha256']==status['checkpoint_sha256'];continue
                x,oldgeo,noisy,target,exposure,eyes=ev.load_sample(s,verified);del oldgeo,noisy
                g={k:v[None].to(device).float() for k,v in load_geometry(s,index).items()}
                if i==rank:ev.infer(net,x,g,exposure)
                torch.cuda.synchronize();start=time.perf_counter();y=ev.infer(net,x,g,exposure);torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                a=ev.transform_feature(y,'hdr','srgb',1.);b=ev.transform_feature(target,'hdr','srgb',1.)
                metrics=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=eye,hdr_mse=mse,hdr_rmse=math.sqrt(mse),psnr=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
                           ssim=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ('hdr_mse','hdr_rmse','psnr','ssim'));metrics.append(v)
                write(rp,dict(sample=s['id'],scene=s['scene'],model='scf-on',reuse='on',layer=layer,metrics=metrics,
                              forward_ms_pair=ms,rank=rank,checkpoint_sha256=status['checkpoint_sha256']))
                write(directory/f'status-rank{rank}.json',dict(stage='testing',last_sample=i,total=len(samples),pid=os.getpid(),unix=time.time()))
                print('TESTED',layer,rank,i+1,len(samples),flush=True)
                del x,g,target,y,a,b
        dist.barrier()
        if rank==0:
            rows=[read(directory/f'rank{i%2}'/f'{i:03d}.json') for i in range(len(samples))]
            assert [r['sample'] for r in rows]==[s['id'] for s in samples]
            assert len({r['sample'] for r in rows})==len(rows)
            write(directory/'summary.json',dict(complete=True,results={'scf-on':aggregate(rows)},samples=[r['sample'] for r in rows],
                ranks=[0,1],checkpoint=record(cp),by_scene={scene:aggregate([r for r in rows if r['scene']==scene]) for scene in sorted({r['scene'] for r in rows})}))
        dist.barrier()
    if rank==0:
        if smoke:write(OUT/'audits/eval-smoke.json',dict(complete=True,world_size=2,pairs=2,checkpoint=record(cp),seconds=time.time()-begin))
        else:report()
    dist.barrier();dist.destroy_process_group()
def report():
    lines=['SCF-OIDN / reuse-on：最终第2000轮','',
           'SCF本轮实测；其余方法复用相同样本及协议的既有评测。Official-Weights不是native RT API。',
           '两张GPU按样本分片；无验证选模。HDR RMSE↓，sRGB PSNR↑，sRGB SSIM↑。','']
    combined={};csvrows=[]
    for layer,title in [('kitchen','未见场景 kitchen'),('oldnoise','旧姿态＋旧噪声'),('newnoise','旧姿态＋新噪声'),('newpose','新姿态＋新噪声')]:
        _,prior=cohort(layer);old=read(prior/'summary.json');new=read(OUT/'evaluation'/layer/'summary.json');assert new['complete']
        merged={**old['results'],**new['results']};combined[layer]=merged
        lines += [title,'','| Reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---|---:|---:|---:|']
        for key,label in [('noisy','Noisy'),('official-weight','Official-Weights'),('mono-ft-on','Mono-FT'),('pa-on','PA'),('c-on','C'),('scf-on','SCF-OIDN')]:
            v=merged[key];assert all(math.isfinite(v[k]) for k in ('hdr_rmse','psnr','ssim'))
            lines.append(f"| on | {label} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
            csvrows.append([layer,'on',label,v['hdr_rmse'],v['psnr'],v['ssim']])
        lines.append('')
    import csv
    (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    with (OUT/'results-summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cohort','reuse','model','hdr_rmse','srgb_psnr','srgb_ssim']);w.writerows(csvrows)
    write(OUT/'results-summary.json',dict(complete=True,results=combined,unix=time.time()))
if __name__=='__main__':main()
