"""Both GPUs shard the same four fixed cohorts, no training or checkpoint selection."""
from high_common import *
OUT=ROOT
def cohort(layer):
    if layer=='kitchen':return BASE/'config/test-off.json',BASE/'evaluation-hdr-20260923/off'
    if layer=='oldnoise':return BASE/'evaluation-train-spot-20260923/off/manifest.json',BASE/'evaluation-train-spot-20260923/off'
    return BASE/'three-layer-spot-20260923/manifests'/f'{layer}-off.json',BASE/'three-layer-spot-20260923/evaluation'/layer/'off'
_HighPair=Pair
class Pair(_HighPair):
    def forward(self,x,g=None):return super().forward(x)
import datetime,importlib.util,statistics
import torch.distributed as dist
def aggregate(rows):
    vals=[v for r in rows for v in r['metrics']]
    return dict(hdr_rmse=statistics.mean(v['hdr_rmse'] for v in vals),
                psnr=statistics.mean(v['psnr'] for v in vals),ssim=statistics.mean(v['ssim'] for v in vals),
                pairs=len(rows),eye_images=len(vals),median_forward_ms_pair=statistics.median(r['forward_ms_pair'] for r in rows))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--epoch',type=int,default=2000)
    args=parser.parse_args();smoke=args.smoke;epoch=args.epoch;torch.set_num_threads(4)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==2
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.backends.cudnn.benchmark=True
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=20))
    if not smoke:source_audit()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    assert smoke or epoch in (1500,2000)
    status=read(OUT/('smoke' if smoke else 'results')/'high-ft-off/status.json')
    assert status['stage'] in ('complete','paused_for_evaluation') and status['epoch']==epoch
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['smoke']==smoke and saved['epoch']==epoch and saved['config']['reuse']=='off' and saved['config']['kind']=='high-ft'
    net=Pair();net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==status['model_sha256']
    net=net.to(device).half().eval()
    spec=importlib.util.spec_from_file_location('prior_scf_eval',BASE/'evaluation-20260923/evaluate.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    verified={};begin=time.time()
    dest=OUT/('eval-smoke' if smoke else 'evaluation')/f'epoch-{epoch:04d}'
    layers=('oldnoise',) if smoke else ('kitchen','oldnoise','newnoise','newpose')
    for layer in layers:
        mf,prior=cohort(layer);samples=read(mf)['samples'];samples=samples[:2] if smoke else samples
        assert all(s['reuse']=='off' for s in samples)
        directory=dest/layer;directory.mkdir(parents=True,exist_ok=True)
        if rank==0:
            protocol=dict(checkpoint=record(cp),manifest=record(mf),geometry=None,
                exposure='shared geometric-mean pair, noisy-offly inference',metrics='official Hable display exposure1 + sRGB PSNR/SSIM; linear HDR RMSE',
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
                g={}
                if i==rank:ev.infer(net,x,g,exposure)
                torch.cuda.synchronize();start=time.perf_counter();y=ev.infer(net,x,g,exposure);torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                a=ev.transform_feature(y,'hdr','srgb',1.);b=ev.transform_feature(target,'hdr','srgb',1.)
                metrics=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=eye,hdr_mse=mse,hdr_rmse=math.sqrt(mse),psnr=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
                           ssim=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ('hdr_mse','hdr_rmse','psnr','ssim'));metrics.append(v)
                write(rp,dict(sample=s['id'],scene=s['scene'],model='high-ft-off',reuse='off',layer=layer,metrics=metrics,
                              forward_ms_pair=ms,rank=rank,checkpoint_sha256=status['checkpoint_sha256']))
                write(directory/f'status-rank{rank}.json',dict(stage='testing',last_sample=i,total=len(samples),pid=os.getpid(),unix=time.time()))
                print('TESTED',layer,rank,i+1,len(samples),flush=True)
                del x,g,target,y,a,b
        dist.barrier()
        if rank==0:
            rows=[read(directory/f'rank{i%2}'/f'{i:03d}.json') for i in range(len(samples))]
            assert [r['sample'] for r in rows]==[s['id'] for s in samples]
            assert len({r['sample'] for r in rows})==len(rows)
            write(directory/'summary.json',dict(complete=True,results={'high-ft-off':aggregate(rows)},samples=[r['sample'] for r in rows],
                ranks=[0,1],checkpoint=record(cp),by_scene={scene:aggregate([r for r in rows if r['scene']==scene]) for scene in sorted({r['scene'] for r in rows})}))
        dist.barrier()
    if rank==0:
        if smoke:write(OUT/'audits'/f'eval-smoke-epoch{epoch}.json',dict(complete=True,world_size=2,pairs=2,epoch=epoch,checkpoint=record(cp),seconds=time.time()-begin))
        else:report(epoch,cp)
    dist.barrier();dist.destroy_process_group()
def report(epoch,cp):
    dest=OUT/'evaluation'/f'epoch-{epoch:04d}'
    lines=[f'High-FT / reuse-off：第{epoch}轮'+('（阶段测试）' if epoch<2000 else '（最终测试）'),'',
           'SCF本轮实测；其余方法复用相同样本及协议的既有评测。Official-Weights不是native RT API。',
           '两张GPU按样本分片；无验证选模。HDR RMSE↓，sRGB PSNR↑，sRGB SSIM↑。','']
    combined={};csvrows=[]
    for layer,title in [('kitchen','未见场景 kitchen'),('oldnoise','旧姿态＋旧噪声'),('newnoise','旧姿态＋新噪声'),('newpose','新姿态＋新噪声')]:
        _,prior=cohort(layer);old=read(prior/'summary.json');new=read(dest/layer/'summary.json');assert new['complete']
        assert new['checkpoint']==record(cp)
        merged={**old['results'],**new['results']};combined[layer]=merged
        baseline=read(Path('/data2/syq/stereo-oidn-scf-off-20261012')/'evaluation/epoch-2000'/layer/'summary.json')
        assert baseline['complete'] and set(baseline['samples'])==set(new['samples'])
        merged.update(baseline['results'])
        wc=read(Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/'off/summary.json')
        assert wc['complete'] and set(wc['samples'])==set(new['samples'])
        merged.update(wc['results'])
        wide=read(Path('/data2/syq/stereo-oidn-scf-wide-20261018/off/evaluation/epoch-2000')/layer/'summary.json')
        assert wide['complete'] and set(wide['samples'])==set(new['samples'])
        merged.update(wide['results'])
        lines += [title,'','| Reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---|---:|---:|---:|']
        for key,label in [('noisy','Noisy'),('official-weight','Official-Weights'),('mono-ft-off','Mono-FT'),('pa-off','PA'),('c-off','C'),('wc-off','WC-OIDN'),('scf-off','SCF-OIDN'),('scf-wide-off','SCF-WideCanvas H4→H2'),('high-ft-off','High-FT')]:
            v=merged[key];assert all(math.isfinite(v[k]) for k in ('hdr_rmse','psnr','ssim'))
            lines.append(f"| off | {label} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
            csvrows.append([layer,'off',label,v['hdr_rmse'],v['psnr'],v['ssim']])
        lines.append('')
    import csv
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    with (dest/'results-summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cohort','reuse','model','hdr_rmse','srgb_psnr','srgb_ssim']);w.writerows(csvrows)
    write(dest/'results-summary.json',dict(complete=True,epoch=epoch,checkpoint=record(cp),results=combined,unix=time.time()))
    if epoch==2000:
        for name in ('RESULTS.txt','results-summary.csv','results-summary.json'):shutil.copy2(dest/name,OUT/name)
if __name__=='__main__':main()
