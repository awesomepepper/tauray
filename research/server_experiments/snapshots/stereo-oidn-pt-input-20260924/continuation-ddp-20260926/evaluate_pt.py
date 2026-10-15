"""Two independent GPU shards; kitchen only, original HDR + upstream sRGB metrics."""
import sys,time,statistics,argparse,importlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pt_common import *
from capture import authenticated
from dataset import transform_feature
from image import compare_images
OUT=HERE/'evaluation'
INPUTS=DATA/'evaluation-20260926/inputs'
NAMES=['noisy','official-weight','pa-pt','mono-ft-pt']

def verify():
    verify_sources()
    for rel,h in read(HERE/'evaluation-source.json')['files'].items():assert sha(HERE/rel)==h,rel
    assert sha(ROOT/'dataset_manifest.json')==read(ROOT/'audits/ready-to-train.json')['data_sha256']

def states():return {s['name']:s for s in read(ROOT/'plan.json')['states']}
def selected(gpu):
    samples=read(ROOT/'config/test.json')['samples']
    assert len(samples)==160 and all(s['scene']=='kitchen' and s['split']=='test' for s in samples)
    return samples[gpu::2]
def prepare_one(s,state,d):
    done=d/'complete.json'
    if done.exists():
        m=read(done);authenticated(m['input']);return m
    assert not d.exists(),f'Incomplete evaluation input needs inspection: {d}'
    reserve();d.mkdir(parents=True)
    raw=read(Path(s['raw'])/'complete.json');assert raw['sample']==s
    for r in raw['outputs']:authenticated(r)
    source=state['source'];authenticated(source['sample_archive'])
    # Exposure depends only on the new PT noisy input, never reference/target.
    color=raw_pair(s['raw']);assert color.min()>=0
    e,eyes=official.pair_exposure(color)
    with np.load(source['sample_archive']['path']) as z:alb=z['albedo'];nrm=z['normal']
    dev='cuda:0';noisy=torch.from_numpy(color).to(dev)
    with torch.no_grad():
        x=torch.cat([official.PUTransferFunction().forward(noisy*e),
            torch.from_numpy(np.clip(alb,0,1)).to(dev),torch.from_numpy(np.clip(nrm,-1,1)*.5+.5).to(dev)],1).half().cpu().numpy()
    assert x.shape==(2,9,1760,1680) and np.isfinite(x).all();save_array(d/'input.npy',x)
    m=dict(complete=True,sample=s,input=record(d/'input.npy'),exposure=e,eye_exposures=eyes,
        exposure_source='new PT noisy only; no reference reads',raw=raw['outputs'],source_aux=source['sample_archive'],
        original_aux_contract='raster albedo, world-space shading normal; shared with PA and previous study',
        preprocess='official PU forward FP32, no training-only max clamp, auxiliary map then FP16 cast',unix=time.time())
    write(done,m);return m

def prepare(gpu):
    configure_gpu(gpu);torch.set_num_threads(4);verify();assert torch.cuda.device_count()==1
    table=states();samples=selected(gpu);records=[]
    for i,s in enumerate(samples):
        prepare_one(s,table[s['state']],INPUTS/s['id']);records.append(record(INPUTS/s['id']/'complete.json'))
        write(OUT/f'prepare-status-{gpu}.json',dict(stage='preparing',completed=i+1,total=len(samples),unix=time.time()))
        print('PREPARED',gpu,i+1,len(samples),s['id'],flush=True)
    write(OUT/f'prepared-{gpu}.json',dict(complete=True,records=records,source_sha256=sha(HERE/'evaluation-source.json')))

def infer(net,x,g,e):
    with torch.autocast('cuda',dtype=torch.float16):y=net(x,g)
    y=official.PUTransferFunction().inverse(y[0].float().clamp(min=0))/e
    assert torch.isfinite(y).all();return y
def metrics(output,target):
    a=transform_feature(output,'hdr','srgb',1.);b=transform_feature(target,'hdr','srgb',1.)
    rows=[]
    for eye in range(2):
        mse=float((output[eye].double()-target[eye].double()).square().mean())
        row=dict(eye=['left','right'][eye],hdr_mse=mse,hdr_rmse=math.sqrt(mse),
            srgb_psnr=float(compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
            srgb_ssim=float(compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
        assert all(math.isfinite(row[k]) for k in ['hdr_mse','hdr_rmse','srgb_psnr','srgb_ssim']);rows.append(row)
    return rows

def networks(smoke=False):
    nets={'official-weight':model('mono-ft').eval().cuda().half()};sources={'official-weight':record(official.WEIGHT)}
    for kind in ['pa','mono-ft']:
        if kind=='pa':status=read(ROOT/'formal/pa-pt/status.json')
        elif smoke:status=read(HERE/'smoke/mono-ft-pt/status.json')
        else:status=read(HERE/'formal/mono-ft-pt/status.json')
        assert status['stage']=='complete' and (smoke and kind=='mono-ft' or status['epoch']==400)
        r=status['checkpoint'];authenticated(r);saved=torch.load(r['path'],map_location='cpu',weights_only=True)
        assert saved['config']['kind']==kind and saved['epoch']==status['epoch']
        net=model(kind);net.load_state_dict(saved['model_state'],strict=True)
        assert official.state_hash(net)==saved['model_sha256']==status['model_sha256']
        nets[kind+'-pt']=net.eval().cuda().half();sources[kind+'-pt']=r
    return nets,sources

def evaluate(gpu,smoke=False):
    configure_gpu(gpu);torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;verify()
    dest=OUT/(f'smoke-{gpu}' if smoke else f'gpu-{gpu}');assert not dest.exists();dest.mkdir(parents=True)
    table=states();samples=selected(gpu)
    if smoke:
        # Train scene only for evaluator validation; no kitchen-based tuning.
        s=next(s for s in read(ROOT/'config/train.json')['samples'] if s['state']=='bathroom-d1-p00' and s['spp']==[1,16][gpu] and s['slot']==0)
        samples=[s];prepare_one(s,table[s['state']],INPUTS/s['id'])
    else:
        prep=read(OUT/f'prepared-{gpu}.json');assert prep['complete'] and prep['source_sha256']==sha(HERE/'evaluation-source.json')
        for rec in prep['records']:authenticated(rec)
    nets,sources=networks(smoke);rows=[];verified=set();begin=time.time()
    write(dest/'protocol.json',dict(sources=sources,python=sys.executable,gpu_uuid=GPUS[gpu],code=record(__file__),
        inference='full-frame FP16 weights+autocast, FP32 geometry, noisy-only shared-pair autoexposure, official PU forward/inverse',
        metrics='original-linear HDR RMSE; upstream Hable+sRGB display exposure1 PSNR and SSIM; full frame no mask/crop',
        official_weight='official OIDN2.5.1 UNet+TZA, independent eye processing with pair-shared exposure; NOT native RT API',
        aggregation='mean per-eye metrics, separate SPP buckets; overall is equal-weight over all test eyes',
        timings='synchronized eager GPU forward+inversePU; excludes input preparation and metrics, not optimized native RT benchmark',
        smoke=smoke))
    with torch.inference_mode():
        for i,s in enumerate(samples):
            state=table[s['state']];source=state['source'];meta=read(INPUTS/s['id']/'complete.json');authenticated(meta['input'])
            for r in meta['raw']+[source['static_archive'],source['geometry_archive']]:
                if r['path'] not in verified:authenticated(r);verified.add(r['path'])
            x=torch.from_numpy(np.load(meta['input']['path'])).cuda().unsqueeze(0);e=meta['exposure']
            noisy=torch.from_numpy(raw_pair(s['raw'])).cuda().float()
            with np.load(source['static_archive']['path']) as z:target=torch.from_numpy(z['target']).cuda().float()
            with np.load(source['geometry_archive']['path']) as z:g={k:torch.from_numpy(z[k]).unsqueeze(0).cuda().float() for k in GEO}
            assert target.min()>=0 and noisy.min()>=0
            if smoke:
                # Reproduce previous evaluator input construction independently;
                # do not substitute reference-exposed training cache.
                with np.load(source['sample_archive']['path']) as z:alb=z['albedo'];nrm=z['normal']
                oracle=torch.cat([official.PUTransferFunction().forward(noisy*e),torch.from_numpy(np.clip(alb,0,1)).cuda(),torch.from_numpy(np.clip(nrm,-1,1)*.5+.5).cuda()],1).unsqueeze(0).half()
                assert torch.equal(x,oracle)
                mono=nets['official-weight'];a=infer(mono,x,g,e)
                changed=x.clone();changed[:,1,:3]=0;b=infer(mono,changed,g,e)
                assert torch.equal(a[0],b[0]),'Official baseline must be independent across eyes after exposure is fixed'
                del oracle,changed,a,b
            for name in NAMES:
                if name=='noisy':y=noisy;ms=None
                else:
                    if i==0:
                        warm=infer(nets[name],x,g,e);del warm
                    torch.cuda.synchronize();t=time.perf_counter();y=infer(nets[name],x,g,e);torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                row=dict(sample=s['id'],state=s['state'],spp=s['spp'],slot=s['slot'],model=name,exposure=e,
                    metrics=metrics(y,target),forward_ms_pair=ms);rows.append(row)
                with (dest/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                del y
            del x,g,noisy,target
            write(dest/'status.json',dict(stage='testing',completed=i+1,total=len(samples),unix=time.time()))
            print('TESTED',gpu,i+1,len(samples),s['id'],flush=True)
    write(dest/'complete.json',dict(complete=True,pairs=len(samples),rows=len(rows),results=record(dest/'samples.jsonl'),
        seconds=time.time()-begin,source_sha256=sha(HERE/'evaluation-source.json'),smoke=smoke))

def merge():
    verify();rows=[]
    for gpu in [0,1]:
        d=OUT/f'gpu-{gpu}';c=read(d/'complete.json');assert c['complete'] and c['pairs']==80 and c['source_sha256']==sha(HERE/'evaluation-source.json')
        authenticated(c['results']);rows.extend(json.loads(l) for l in (d/'samples.jsonl').read_text().splitlines())
    assert len(rows)==640 and len({(r['sample'],r['model']) for r in rows})==640
    expected={(s['id'],name) for s in read(ROOT/'config/test.json')['samples'] for name in NAMES}
    assert {(r['sample'],r['model']) for r in rows}==expected
    def aggregate(subset):
        out={}
        for name in NAMES:
            group=[r for r in subset if r['model']==name];eyes=[v for r in group for v in r['metrics']]
            out[name]={k:statistics.mean(v[k] for v in eyes) for k in ['hdr_rmse','srgb_psnr','srgb_ssim']}
            timing=[r['forward_ms_pair'] for r in group if r['forward_ms_pair'] is not None]
            out[name].update(pairs=len(group),eye_images=len(eyes),hdr_rmse_global=math.sqrt(statistics.mean(v['hdr_mse'] for v in eyes)),
                median_forward_ms_pair=statistics.median(timing) if timing else None)
        return out
    result=dict(complete=True,scene='kitchen',pairs=160,overall=aggregate(rows),
        by_spp={str(s):aggregate([r for r in rows if r['spp']==s]) for s in [1,2,4,8,16]},unix=time.time())
    write(OUT/'summary.json',result)
    report=['# PT-input kitchen test','', 'Full-frame, two seeds per SPP and sixteen poses. Mean per-eye metrics.','',
        'Official-weight means independent-eye official UNet/TZA with shared noisy-only exposure, not native OIDN RT API.','']
    for label,group in [('Overall',result['overall'])]+[(f'{s} SPP',v) for s,v in result['by_spp'].items()]:
        report += ['## '+label,'','| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---:|---:|---:|']
        for name,v in group.items():report.append(f"| {name} | {v['hdr_rmse']:.6f} | {v['srgb_psnr']:.4f} | {v['srgb_ssim']:.6f} |")
        report.append('')
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n');print('EVALUATION COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate','smoke','merge']);p.add_argument('--gpu',type=int,choices=[0,1],default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.gpu)
    elif a.action=='merge':merge()
    else:evaluate(a.gpu,a.action=='smoke')
