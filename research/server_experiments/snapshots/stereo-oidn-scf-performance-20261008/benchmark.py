"""Same-GPU eager and CUDA Graph benchmarks; no training/model-source edits."""
import os,sys,time,json,math,statistics,gc,argparse,importlib.util,subprocess,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
SCF=Path('/data2/syq/stereo-oidn-scf-20261008')
# PA/C must retain their actual FP32 transfer wrappers from the original run.
sys.path.insert(0,str(BASE))
import core as b
import torch,numpy as np
import stereo_oidn
stereo_oidn.__path__.append(str(SCF/'code/stereo_oidn'))
sys.path.insert(0,str(SCF))
import common as scf
from stereo_oidn.geometry import GeometryBundle,materialize_geometry_pyramid
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
from stereo_oidn import transfers,models
spec=importlib.util.spec_from_file_location('fixed_eval',BASE/'evaluation-20260923/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
NAMES=('official-weight','mono-ft-on','pa-on','c-on','scf-on')
class FrozenSCF(torch.nn.Module):
    """Load every tensor from the trained checkpoint, without legacy registry lookup."""
    def __init__(self):
        super().__init__();self.network=scf.StereoCenterFusionOIDN()
    def forward(self,x,g):
        geometry=SCFGeometry({scale:SCFLevel(*(g[f'{scale}_{k}'] for k in ('grid','valid','center_depth','visibility'))) for scale in (2,4)},tuple(x.shape[-2:]))
        return self.network(x,geometry)
def telemetry():
    return subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip()
def stats(values):
    return dict(median_ms=statistics.median(values),mean_ms=statistics.mean(values),p10_ms=float(np.percentile(values,10)),
                p90_ms=float(np.percentile(values,90)),p95_ms=float(np.percentile(values,95)),min_ms=min(values),max_ms=max(values),n=len(values))
def measure(fn,n,warm):
    for _ in range(warm):y=fn()
    torch.cuda.synchronize();gpu=[];wall=[];torch.cuda.reset_peak_memory_stats()
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    for _ in range(n):
        t=time.perf_counter();start.record();y=fn();end.record();end.synchronize()
        wall.append((time.perf_counter()-t)*1000);gpu.append(start.elapsed_time(end))
    return dict(gpu=stats(gpu),wall=stats(wall),gpu_ms=gpu,wall_ms=wall,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
def model(name):
    if name=='scf-on':
        meta=b.read(SCF/'results/scf-on/milestones/epoch-1500.json');cp=Path(meta['checkpoint']);net=FrozenSCF()
    else:
        protocol=b.read(BASE/'evaluation-hdr-20260923/on/protocol.json')
        cp=Path(protocol['sources'][name]['path'])
        net=b.PairNetwork('mono-ft' if name in ('official-weight','mono-ft-on') else name.split('-')[0])
    if name!='official-weight':
        saved=torch.load(cp,map_location='cpu',weights_only=True);net.load_state_dict(saved['model_state'],strict=True)
        assert b.state_hash(net)==saved['model_sha256'];epoch=saved['epoch']
    else:epoch=0
    net=net.cuda().half().eval()
    return net,dict(checkpoint=b.record(cp),epoch=epoch)
def prepare(s):
    x,g,noisy,target,exposure,eyes=ev.load_sample(s,{})
    with np.load(s['sample_archive']['path']) as z:
        alb=torch.from_numpy(z['albedo']).cuda().float();nrm=torch.from_numpy(z['normal']).cuda().float()
    index=b.read(SCF/'geometry-index.json')['samples']
    gg={k:v[None].cuda().float() for k,v in scf.load_geometry(s,index).items()}
    sg=SCFGeometry({scale:SCFLevel(*(gg[f'{scale}_{k}'] for k in ('grid','valid','center_depth','visibility'))) for scale in (2,4)},(1760,1680))
    pg=materialize_geometry_pyramid(GeometryBundle(**g),scales=(1,2,4,8,16))
    return x,g,pg,gg,sg,noisy,alb,nrm,target,exposure
def prepared_forward(net,name,x,pg,sg):
    if name in ('official-weight','mono-ft-on'):
        y=net.network(x.flatten(0,1));return y.reshape(1,2,*y.shape[1:])
    return net.network(x,sg if name=='scf-on' else pg)
def difference(a,ref):
    d=a.float()-ref.float()
    return dict(max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()),
                relative_l2=float(d.square().sum().sqrt()/ref.float().square().sum().sqrt().clamp_min(1e-12)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=NAMES,required=True);ap.add_argument('--layout',choices=['nchw','channels_last'],required=True)
    ap.add_argument('--samples',default='0,16,30');ap.add_argument('--reps',type=int,default=30);ap.add_argument('--warmup',type=int,default=12);ap.add_argument('--tag',default='main')
    a=ap.parse_args();assert (SCF/'PAUSED').exists();assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID
    torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark=True;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    assert Path(transfers.__file__)==BASE/'code/stereo_oidn/transfers.py'
    assert hasattr(transfers.masked_grid_sample,'__wrapped__') and hasattr(transfers.depth_aware_splat,'__wrapped__')
    dest=P/a.tag/f'{a.model}-{a.layout}';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'complete.json').exists()
    indices=[int(i) for i in a.samples.split(',')];samples=b.read(BASE/'config/test-on.json')['samples']
    net,source=model(a.model);before=telemetry();allrows=[]
    protocol=dict(model=a.model,layout=a.layout,gpu_uuid=UUID,gpu_name=torch.cuda.get_device_name(),python=sys.executable,
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision='FP16 weights+autocast; FP32 geometry',
        size=[1680,1760],eyes=2,pair_batch=1,reps=a.reps,warmup=a.warmup,samples=[samples[i]['id'] for i in indices],source=source,
        code={str(p):b.sha(p) for p in [Path(__file__),Path(models.__file__),Path(transfers.__file__),Path(scf.sys.modules['stereo_oidn.scf_model'].__file__)]},
        core_boundary='GPU PU-domain input and per-frame prepared geometry -> PU-domain stereo output',
        pipeline_boundary='GPU raw color/albedo/normal + provided shared exposure + prepared geometry -> HDR stereo output; includes PU input packing and inverse PU',
        excluded=['file I/O','host/device transfers','CPU exposure estimation','geometry generation','quality metrics','debug/finite assertions'],
        graph='CUDA Graph replay of identical PyTorch ops; no torch.compile or kernel fusion',original_sources_unchanged=True)
    b.write(dest/'protocol.json',protocol)
    with torch.inference_mode():
      for idx in indices:
        assert (SCF/'PAUSED').exists();s=samples[idx]
        x,g,pg,gg,sg,noisy,alb,nrm,target,exposure=prepare(s)
        net.to(memory_format=torch.contiguous_format)
        with torch.autocast('cuda',dtype=torch.float16):ref=net(x,gg if a.model=='scf-on' else g).float().clone()
        assert torch.isfinite(ref).all()
        if a.layout=='channels_last':
            net.to(memory_format=torch.channels_last)
            x=x.flatten(0,1).contiguous(memory_format=torch.channels_last).reshape(x.shape)
        def core():
            with torch.autocast('cuda',dtype=torch.float16):return prepared_forward(net,a.model,x,pg,sg)
        def pipeline():
            packed=torch.cat((b.PUTransferFunction().forward(noisy*exposure),alb.clamp(0,1),nrm.clamp(-1,1)*.5+.5),1).half()
            if a.layout=='channels_last':packed=packed.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.float16):y=prepared_forward(net,a.model,packed[None],pg,sg)
            return b.PUTransferFunction().inverse(y[0].float().clamp(min=0))/exposure
        out=core();assert torch.isfinite(out).all();delta=difference(out,ref)
        assert delta['rmse']<5e-4 and delta['max_abs']<.03,delta
        refhdr=b.PUTransferFunction().inverse(ref[0].clamp(min=0))/exposure
        phdr=pipeline();assert torch.isfinite(phdr).all()
        displays=[ev.transform_feature(v,'hdr','srgb',1.) for v in (phdr,refhdr,target)]
        psnr=[statistics.mean(float(ev.compare_images(v[i:i+1],displays[2][i:i+1],'psnr')) for i in range(2)) for v in displays[:2]]
        assert abs(psnr[0]-psnr[1])<.05,psnr
        row=dict(sample=s['id'],model=a.model,layout=a.layout,correctness=delta,psnr=psnr[0],reference_psnr=psnr[1],timings={})
        del out,phdr,refhdr,displays,ref
        for scope,fn in [('core',core),('pipeline',pipeline)]:
            row['timings'][scope]={}
            row['timings'][scope]['eager']=measure(fn,a.reps,a.warmup)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):warm=fn()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();del warm
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):graph_output=fn()
            graph.replay();torch.cuda.synchronize();expected=fn();torch.cuda.synchronize()
            graph_delta=difference(graph_output,expected)
            # HDR inverse-PU magnifies one FP16 ULP, also observed in repeated
            # eager runs. Validate in normalized PU and against actual quality.
            if scope=='core':pu_delta=graph_delta
            else:
                pu_delta=difference(b.PUTransferFunction().forward(graph_output*exposure),
                                    b.PUTransferFunction().forward(expected*exposure))
                target_srgb=ev.transform_feature(target,'hdr','srgb',1.)
                psnrs=[];rmses=[]
                for value in (graph_output,expected):
                    srgb=ev.transform_feature(value,'hdr','srgb',1.)
                    psnrs.append(statistics.mean(float(ev.compare_images(srgb[i:i+1],target_srgb[i:i+1],'psnr')) for i in range(2)))
                    rmses.append(float((value.double()-target.double()).square().mean().sqrt()))
                graph_delta.update(psnr_difference=psnrs[0]-psnrs[1],hdr_rmse_difference=rmses[0]-rmses[1])
                assert abs(psnrs[0]-psnrs[1])<.01 and abs(rmses[0]-rmses[1])/rmses[1]<.005,graph_delta
                del target_srgb,srgb,value
            assert pu_delta['rmse']<5e-4 and pu_delta['max_abs']<.003,pu_delta
            graph_delta['pu_domain']=pu_delta.copy()
            def replay():graph.replay();return graph_output
            row['timings'][scope]['graph']=measure(replay,a.reps,a.warmup)
            row['timings'][scope]['graph']['correctness']=graph_delta
            del replay,graph_output,expected;graph.reset();del graph;gc.collect();torch.cuda.empty_cache()
        if a.model in ('pa-on','c-on'):
            row['geometry_pyramid']=measure(lambda:materialize_geometry_pyramid(GeometryBundle(**g),scales=(1,2,4,8,16)),10,3)
        row['telemetry']=telemetry();b.write(dest/f'sample-{idx:02d}.json',row);allrows.append(row)
        print('DONE',a.model,a.layout,idx,{k:{m:round(t['gpu']['median_ms'],3) for m,t in v.items()} for k,v in row['timings'].items()},flush=True)
        del core,pipeline,x,g,pg,gg,sg,noisy,alb,nrm,target;gc.collect();torch.cuda.empty_cache()
    b.write(dest/'complete.json',dict(complete=True,protocol=protocol,rows=allrows,telemetry_before=before,telemetry_after=telemetry(),unix=time.time()))
if __name__=='__main__':main()
