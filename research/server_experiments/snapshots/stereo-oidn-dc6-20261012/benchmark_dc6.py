"""Controlled single-GPU post-training comparison; no concurrent WC work."""
from common import *
WC=Path('/data2/syq/stereo-oidn-warp-concat-20261010')
sys.path.insert(0,str(WC/'code'))
from warp_concat import WarpConcatOIDN
import importlib.util,statistics,gc,subprocess
import stereo_oidn
SCF=Path('/data2/syq/stereo-oidn-scf-20261008')
stereo_oidn.__path__.append(str(SCF/'code/stereo_oidn'))
from stereo_oidn.scf_model import StereoCenterFusionOIDN
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
from stereo_oidn.geometry import GeometryBundle,materialize_geometry_pyramid
spec=importlib.util.spec_from_file_location('wc_benchmark_ev',BASE/'evaluation-20260923/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)

class SCFPair(torch.nn.Module):
    def __init__(self):super().__init__();self.network=StereoCenterFusionOIDN()

def measure(fn,reps=30,warm=12):
    for _ in range(warm):y=fn()
    torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();values=[]
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record();y=fn();end.record();end.synchronize();values.append(start.elapsed_time(end))
    return dict(median_ms=statistics.median(values),p95_ms=float(np.percentile(values,95)),samples_ms=values,
                baseline_allocated_mib=baseline/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                additional_peak_mib=(torch.cuda.max_memory_allocated()-baseline)/2**20)

def load_model(name,mode):
    if name=='dc6':
        meta=read(OUT/'results'/('dc6-'+mode)/'status.json');cp=Path(meta['checkpoint']);net=Pair()
    elif name=='wc':
        meta=read(WC/'results'/('wc-'+mode)/'status.json');cp=Path(meta['checkpoint']);net=WarpConcatOIDN(base.build_model('mono-ft')[0])
    elif name=='scf':
        meta=read(SCF/'results/scf-on/status.json');cp=Path(meta['checkpoint']);net=SCFPair()
    else:
        info=read(BASE/'evaluation-hdr-20260923'/mode/'protocol.json')['sources']
        cp=Path(info['official-weight' if name=='official-weight' else name+'-'+mode]['path'])
        net=base.PairNetwork('mono-ft' if name=='official-weight' else name)
    if name!='official-weight':
        state=torch.load(cp,map_location='cpu',weights_only=True);assert state['epoch']==2000
        net.load_state_dict(state['model_state'],strict=True);assert state_hash(net)==state['model_sha256']
    return net.cuda().half().eval(),record(cp)

def main(mode,smoke=False):
    if not smoke:audit()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in raw.strip().splitlines():
        gpu,memory,util=[s.strip() for s in line.split(',')]
        if gpu!=os.environ['CUDA_VISIBLE_DEVICES']:assert int(memory)<1000 and int(util)<=5,'Other GPU must be idle'
    dest=OUT/('performance-smoke' if smoke else 'performance')/mode;dest.mkdir(parents=True,exist_ok=True)
    manifest=BASE/'config'/f'test-{mode}.json'
    samples=read(manifest)['samples'];indices=(0,16,30)
    if smoke:
        samples=read(BASE/'config'/f'train-{mode}.json')['samples'];indices=(0,)
    names=('official-weight','mono-ft','c','pa')+(('scf',) if mode=='on' else ())+('wc','dc6')
    if smoke:names=('official-weight','dc6')
    wcindex=read(WC/'geometry-index.json')['samples'];scfindex=read(SCF/'geometry-index.json')['samples']
    rows=[]
    for name in names:
        if smoke and name=='dc6':
            net=Pair().cuda().half().eval();source=record(base.WEIGHT)
        else:net,source=load_model(name,mode)
        for layout in ('nchw','channels_last'):
            fmt=torch.contiguous_format if layout=='nchw' else torch.channels_last
            net.to(memory_format=fmt)
            for i in indices:
                path=dest/f'{name}-{layout}-{i:03d}.json'
                if path.exists():
                    row=read(path);assert row['source']==source;rows.append(row);continue
                s=samples[i];x,g,noisy,target,e,_=ev.load_sample(s,{})
                with np.load(s['sample_archive']['path']) as z:
                    alb=torch.from_numpy(z['albedo']).cuda().float();nrm=torch.from_numpy(z['normal']).cuda().float()
                wg=None
                if name=='wc':
                    d=Path('/data1/syq/stereo-oidn-warp-concat-20261010/geometry')/wcindex[s['id']]['key']
                    wg={k:torch.from_numpy(np.load(d/(k+'.npy')))[None].cuda().float() for k in ('grid','mask')}
                pg=materialize_geometry_pyramid(GeometryBundle(**g),scales=(1,2,4,8,16)) if name in ('pa','c') else None
                if name not in ('pa','c'):g=None
                sg=None
                if name=='scf':
                    d=Path('/data1/syq/stereo-oidn-scf-20261008/geometry')/scfindex[s['id']]['key']
                    levels={}
                    for scale in (2,4):
                        a=[torch.from_numpy(np.load(d/f'{scale}_{k}.npy'))[None].cuda() for k in ('grid','valid','center_depth','visibility')]
                        levels[scale]=SCFLevel(*a)
                    sg=SCFGeometry(levels,tuple(x.shape[-2:]))
                def forward(v):
                    with torch.autocast('cuda',dtype=torch.float16):
                        if name=='dc6':return net(v)
                        if name=='wc':return net(v,wg)
                        if name in ('official-weight','mono-ft'):
                            y=net.network(v.flatten(0,1));return y.reshape(1,2,*y.shape[1:])
                        return net.network(v,sg if name=='scf' else pg)
                with torch.inference_mode():
                    reference=forward(x).clone()
                    x=x.flatten(0,1).contiguous(memory_format=fmt).reshape(x.shape)
                    def core():return forward(x)
                    def pipeline():
                        packed=torch.cat((base.PUTransferFunction().forward(noisy*e),alb.clamp(0,1),nrm.clamp(-1,1)*.5+.5),1).half().contiguous(memory_format=fmt)[None]
                        y=forward(packed);return base.PUTransferFunction().inverse(y[0].float().clamp(min=0))/e
                    actual=core();assert torch.isfinite(actual).all()
                    delta=float((actual.float()-reference.float()).square().mean().sqrt());assert delta<5e-4
                    row=dict(model=name,reuse=mode,layout=layout,sample=s['id'],source=source,pu_layout_rmse=delta,timings={})
                    for scope,fn in (('core',core),('pipeline',pipeline)):
                        ref=fn().clone();row['timings'][scope]={'eager':measure(fn,reps=3 if smoke else 30,warm=3 if smoke else 12)}
                        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(3):out=fn()
                        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):captured=fn()
                        graph.replay();torch.cuda.synchronize()
                        assert torch.isfinite(captured).all()
                        # HDR relative errors can amplify FP16 differences; also check display PSNR to the same target.
                        if scope=='pipeline':
                            tr=ev.transform_feature(target,'hdr','srgb',1.)
                            a=ev.transform_feature(ref,'hdr','srgb',1.);b=ev.transform_feature(captured,'hdr','srgb',1.)
                            pa=statistics.mean(float(ev.compare_images(a[j:j+1],tr[j:j+1],'psnr')) for j in range(2))
                            pb=statistics.mean(float(ev.compare_images(b[j:j+1],tr[j:j+1],'psnr')) for j in range(2))
                            assert abs(pa-pb)<.01
                            row['graph_psnr_delta']=pb-pa
                        else:assert float((captured.float()-ref.float()).square().mean().sqrt())<5e-4
                        row['timings'][scope]['graph']=measure(graph.replay,reps=3 if smoke else 30,warm=3 if smoke else 12)
                        del graph,captured,ref,out
                    write(path,row);rows.append(row);print('BENCHMARKED',name,layout,i,flush=True)
                del x,g,wg,pg,sg,noisy,alb,nrm,target,actual,reference
                gc.collect();torch.cuda.empty_cache()
        del net;gc.collect();torch.cuda.empty_cache()
    write(dest/'summary.json',dict(complete=True,rows=rows,python=sys.executable,torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        boundaries=dict(core='PU input and prepared geometry -> PU outputs; WC includes warp/mask/concat; DC6 includes channel concat, no geometry',
        pipeline='GPU raw color/albedo/normal + supplied shared exposure + prepared geometry -> HDR outputs'),
        excluded=['I/O','H2D/D2H','CPU autoexposure','geometry generation'],
        deployment_caveat='CUDA Graph is launch optimization, not fused native deployment; geometry generation must be measured separately'))
if __name__=='__main__':main(sys.argv[1],smoke='--smoke' in sys.argv)
