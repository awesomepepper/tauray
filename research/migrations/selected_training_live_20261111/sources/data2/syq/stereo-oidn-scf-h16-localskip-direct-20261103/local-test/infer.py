"""Fixed historical 30 ROIs, full-frame matched H16 inference; no ROI reselection."""
from pathlib import Path
import os,sys,json,hashlib,time,importlib.util
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-error-maps-20261018/scf-h4-trained-20261026')
ROOT=OLD.parent
EXP=Path('/data2/syq/stereo-oidn-scf-h16-localskip-direct-20261103/on')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
REG=read(OLD/'regressions-30-on/regions.json')['regions']
SCENES=list(dict.fromkeys(r['scene'] for r in REG))
def worker(variant):
    import torch,numpy as np
    from PIL import Image
    torch.set_num_threads(2);torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.40,0)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.mem_get_info()[0]>24*1024**3,'Insufficient headroom beside training'
    out=P/variant;out.mkdir(exist_ok=True)
    sys.path.insert(0,str(EXP));import common as c
    c.source_audit()
    st=read(c.OUT/'results'/'scf-h16-local-direct-on/status.json')
    assert st['stage']=='complete' and st['epoch']==2000
    cp=Path(st['checkpoint']);assert sha(cp)==st['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert not saved['smoke'] and saved['epoch']==2000 and saved['config']['reuse']=='on'
    assert saved['config']['model_id']=='centered-trunk-h16-h16-scf-local-direct-splat'
    net=c.Pair();net.load_state_dict(saved['model_state'],strict=True);assert c.state_hash(net)==st['model_sha256']
    net=net.eval().cuda().half()
    spec=importlib.util.spec_from_file_location('matched_eval',c.BASE/'evaluation-20260923/evaluate.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    # Legacy PA maps are immediately discarded below; H16 uses its own
    # separately hashed raw-depth/camera maps. Still hash the original archive.
    ev.GEO_FIELDS=[]
    idx=read(c.OUT/'geometry-index.json')['samples'];verified={};rows=[]
    with torch.inference_mode():
        for scene in SCENES:
            layer='kitchen' if scene=='kitchen' else 'newnoise';src=ROOT/'on'/layer/scene
            old=read(src/'sample.json');s=old['sample'];assert s['reuse']=='on'
            done=out/scene/'sample.json'
            if done.exists():
                row=read(done);assert row['sample']==s['id'] and row['exposure']==old['exposure']
                assert sha(row['prior_evaluation'])==row['prior_sha256']
                assert read(row['prior_evaluation'])['checkpoint_sha256']==sha(cp)
                a=np.load(out/scene/'srgb_pixel_rmse.npy',mmap_mode='r')
                assert a.shape==(2,1760,1680) and np.isfinite(a).all()
                rows.append(row);print('REUSE VERIFIED',scene,flush=True);continue
            print('LOAD',variant,scene,flush=True)
            x,legacy,noisy,target,exposure,eyes=ev.load_sample(s,verified);del legacy,noisy
            assert abs(exposure-old['exposure'])<1e-7
            ready=Path(idx[s['id']]['ready']['path']);assert sha(ready)==idx[s['id']]['ready']['sha256']
            for f,h in read(ready)['files'].items():assert sha(ready.parent/f)==h
            g={k:v[None].cuda().float() for k,v in c.load_geometry(s,idx).items()}
            y=ev.infer(net,x,g,exposure);assert torch.isfinite(y).all()
            a=ev.transform_feature(y,'hdr','srgb',1.);b=ev.transform_feature(target,'hdr','srgb',1.)
            err=(a-b).square().mean(1).sqrt().cpu().numpy()
            assert err.shape==(2,1760,1680) and np.isfinite(err).all()
            ref=(b[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255+.5).astype(np.uint8)
            assert np.array_equal(ref,np.array(Image.open(src/'left-reference.png')))
            mf,_=c.cohort(layer);samples=read(mf)['samples'];i=next(i for i,q in enumerate(samples) if q['id']==s['id'])
            priorfile=c.OUT/'evaluation/epoch-2000'/layer/f'rank{i%2}'/f'{i:03d}.json';prior=read(priorfile)
            assert prior['sample']==s['id'] and prior['checkpoint_sha256']==sha(cp)
            metrics=[]
            for e in range(2):
                m=dict(eye=e,psnr=float(ev.compare_images(a[e:e+1],b[e:e+1],'psnr')),
                    ssim=float(ev.compare_images(a[e:e+1],b[e:e+1],'ssim')),
                    hdr_rmse=float((y[e].double()-target[e].double()).square().mean().sqrt()))
                pm=next(v for v in prior['metrics'] if v['eye']==e)
                assert abs(m['psnr']-pm['psnr'])<.02 and abs(m['ssim']-pm['ssim'])<2e-4,(scene,m,pm)
                assert abs(m['hdr_rmse']-pm['hdr_rmse'])<1e-4+2e-3*pm['hdr_rmse']
                metrics.append(m)
            dest=out/scene;dest.mkdir(exist_ok=True)
            np.save(dest/'srgb_pixel_rmse.npy',err,allow_pickle=False)
            row=dict(scene=scene,sample=s['id'],exposure=exposure,metrics=metrics,prior_evaluation=str(priorfile),prior_sha256=sha(priorfile))
            write(dest/'sample.json',row);rows.append(row)
            write(out/'progress.json',dict(done=len(rows),total=len(SCENES)))
            print('DONE',variant,scene,flush=True)
            del x,g,y,target,a,b,err;torch.cuda.empty_cache()
    write(out/'complete.json',dict(complete=True,checkpoint=c.record(cp),source=c.record(Path(sys.modules['stereo_oidn.scf_h16_localskip_model'].__file__)),
        rows=rows,python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(),precision='FP16 / FP32 geometry',peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        timing_valid=False,note='Post-training fixed quality checks; not a performance benchmark. Unused legacy PA arrays not loaded; archive still hashed; actual H16 geometry fully verified.',script_sha256=sha(__file__)))

if __name__=='__main__':worker('local')
