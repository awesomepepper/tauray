"""Resumable numerical metrics and reference-specific noise acceptance."""
import sys,math
from core import *
from scoring_windows import VERSION, WINDOWS, scored, RETURN
from skimage.metrics import structural_similarity
import lpips
os.environ['TORCH_HOME']=str(OUT/'cache/torch')
REFS=('mean','split0','split1')
PILOT=[30,*range(52,60),90,119]
LIMITS=dict(psnr=.05,ssim=.001,lpips_vgg=.002,hdr_relative_rmse=.002,nbi_asinh=.02,rho_asinh=.02)

def metric_dir(t,spp,pilot):
    if os.environ.get('VR_ADAPTIVE_TAG','').startswith(VERSION+'-'):return OUT/'metrics-adaptive'/t/os.environ['VR_ADAPTIVE_TAG']/'windows'
    if os.environ.get('VR_ADAPTIVE_TAG'):return OUT/'metrics-adaptive'/t/os.environ['VR_ADAPTIVE_TAG']/('pilot' if pilot else 'full')
    return OUT/'metrics'/t/('pooled' if t=='static' and spp==92160 else f'spp{spp}')/('pilot' if pilot else 'full')
def image_scores(a,b,net):
    ad=display(a);bd=display(b);err=float((ad-bd).double().square().mean());hdr=float((a-b).double().square().mean().sqrt());signal=float(b.double().square().mean().sqrt())
    return dict(psnr=-10*math.log10(max(err,1e-20)),ssim=float(structural_similarity(ad.cpu().numpy().transpose(1,2,0),bd.cpu().numpy().transpose(1,2,0),channel_axis=2,data_range=1,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)),lpips_vgg=float(net(ad[None],bd[None],normalize=True)),hdr_rmse=hdr,hdr_relative_rmse=hdr/max(signal,1e-20))
def aggregate(rows):
    out={}
    for name in (*MODELS,'raw-on','raw-off'):
        out[name]={}
        for reference in (REFS if name in MODELS else ('mean',)):
            out[name][reference]={}
            for eye in (*EYES,'combined'):
                r=[x for x in rows if x['model']==name and x['reference']==reference and (eye=='combined' or x['eye']==eye)]
                if not r:continue
                moments_sum={k:sum(x['moments'][k] for x in r) for k in r[0]['moments']}
                s=finish_moments(moments_sum);s['valid_pixel_observations']=moments_sum['n']
                for k in ('psnr','ssim','lpips_vgg','hdr_rmse','hdr_relative_rmse','valid_fraction','temporal_valid_fraction','newly_visible_fraction'):
                    v=[x[k] for x in r if x.get(k) is not None]
                    if v:s[k]=float(np.mean(v))
                for key,weight in (('bce_linear_rgb','n'),('stereo_difference_mse','n'),('temporal_asinh_mse','temporal_valid_count'),('temporal_residual_mse','temporal_valid_count')):
                    v=[(x[key],x['moments']['n'] if weight=='n' else x[weight]) for x in r if x.get(key) is not None]
                    if v:s[key]=sum(a*b for a,b in v)/sum(b for a,b in v)
                for k in ('stereo_difference','temporal_residual'):
                    if k+'_mse' in s:s[k+'_rmse']=math.sqrt(s[k+'_mse'])
                v=[x['newly_visible_mse'] for x in r if x.get('newly_visible_mse') is not None]
                s['newly_visible_rmse']=math.sqrt(float(np.mean(v))) if v else None
                out[name][reference][eye]=s
    return out
def acceptance(rows,summary):
    failures=[];ratios=[]
    for r in rows:
        if r['model'] not in MODELS or r['reference']!='mean':continue
        for kind,key in (('stereo','bce_asinh'),('temporal','temporal_asinh_mse')):
            a=r.get(f'reference_noise_{kind}');b=r.get(key)
            ratio=a/b if a is not None and b is not None and b>1e-20 else 0. if a==0 and b==0 else None
            ratios.append(dict(model=r['model'],eye=r['eye'],frame=r['frame'],metric=kind,ratio=ratio))
            if ratio is None or ratio>.05:failures.append(dict(kind='reference_noise',**ratios[-1]))
    stability=[];comparisons={}
    for name in MODELS:
        for eye in EYES:
            for metric,tolerance in LIMITS.items():
                a=summary[name]['split0'][eye].get(metric);b=summary[name]['split1'][eye].get(metric)
                delta=abs(a-b) if a is not None and b is not None else None
                row=dict(model=name,eye=eye,metric=metric,split_difference=delta,tolerance=tolerance)
                stability.append(row)
                if delta is None or delta>tolerance:failures.append(dict(kind='split_reference_stability',**row))
    for key in ('psnr','ssim','lpips_vgg','hdr_relative_rmse','bce_asinh','nbi_asinh','rho_asinh','temporal_asinh_mse'):
        effects={k:summary[MODELS[0]][k]['combined'].get(key)-summary[MODELS[1]][k]['combined'].get(key) for k in REFS if summary[MODELS[0]][k]['combined'].get(key) is not None and summary[MODELS[1]][k]['combined'].get(key) is not None}
        if len(effects)==3:
            uncertainty=abs(effects['split0']-effects['split1'])
            comparisons[key]=dict(h16_minus_mono=effects,reference_sensitivity=uncertainty,resolvable_under_split_reference_check=abs(effects['mean'])>uncertainty and effects['split0']*effects['split1']>0,note='reference-sensitivity diagnostic, not a confidence interval or multi-seed significance test')
    return dict(passed=not failures,noise_floor_limit=.05,noise_ratios=ratios,split_stability=stability,failures=failures,comparisons=comparisons)

def calculate(trajectory,spp,pilot=False):
    torch.set_num_threads(4);frames=PILOT if pilot else MEASURE;folder=metric_dir(trajectory,spp,pilot);folder.mkdir(parents=True,exist_ok=True)
    windows=os.environ.get('VR_ADAPTIVE_TAG','').startswith(VERSION+'-')
    if windows:frames=scored(trajectory)
    if pilot and os.environ.get('VR_EVAL_FRAMES'):frames=list(map(int,os.environ['VR_EVAL_FRAMES'].split(',')))
    if (folder/'summary.json').exists():return read(folder/'summary.json')
    scale=ensure_scale();net=None;fixed_maps=None
    captures={trajectory:manifest(trajectory)}
    if windows and trajectory=='lateral':captures[RETURN]=manifest(RETURN)
    for i in frames:
        source=RETURN if windows and trajectory=='lateral' and i in WINDOWS['lateral']['left'] else trajectory
        cap,records=captures[source]
        dest=folder/f'frame-{i:06d}.json'
        if dest.exists():continue
        cache=None
        if os.environ.get('VR_REFERENCE_VIEW'):
            signature=dict(trajectory=trajectory,capture_source=source,frame=i,pilot=pilot,reference=str(reference_frame_dir(trajectory,spp,i)),previous=str(reference_frame_dir(trajectory,spp,i-1)),source_hashes={f:sha(HERE/f) for f in ('evaluate.py','core.py','common.py','legacy_metrics.py')})
            key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
            cache=OUT/'metric-frame-cache'/f'{key}.json'
            if cache.exists():
                prior=read(cache);origin=Path(prior['rows'])
                if origin.exists() and all(Path(a).exists() for a in prior['artifacts']):
                    os.link(origin,dest)
                    for a in prior['artifacts']:
                        target=folder/Path(a).name
                        if not target.exists():os.link(a,target)
                    continue
        status('numerical_metrics',trajectory=trajectory,spp=spp,pilot=pilot,frame=i)
        cur=refs(trajectory,spp,i);prevref=refs(trajectory,spp,i-1)
        g=geometry(cap,records[i]);pg=geometry(cap,records[i-1]);cam=records[i]['cameras'];pcam=records[i-1]['cameras']
        if fixed_maps is None:
            maps=[mapping(g[1-e],g[e],cam[EYES[1-e]],cam[EYES[e]]) for e in range(2)]
            tmaps=[mapping(pg[e],g[e],pcam[EYES[e]],cam[EYES[e]]) for e in range(2)]
            if trajectory=='static':fixed_maps=(maps,tmaps)
        else:maps,tmaps=fixed_maps
        noise=[]
        for e in range(2):
            parts=noise_temporal_components(cur['split0'],cur['split1'],prevref['split0'],prevref['split1'],tmaps[e],e,scale)
            noise.append(dict(reference_noise_stereo=noise_stereo(cur['split0'],cur['split1'],maps[e],e,scale),reference_noise_temporal=parts['total'],reference_noise_temporal_current=parts['current'],reference_noise_temporal_previous=parts['previous']))
        rows=[]
        for name in (*MODELS,'raw-on','raw-off'):
            if name in MODELS:
                pred=load(OUT/'predictions'/source/name/f'{i:06d}.npy');prev=load(OUT/'predictions'/source/name/f'{i-1:06d}.npy')
                if net is None:net=lpips.LPIPS(net='vgg',version='0.1').eval().cuda()
            else:
                model=MODELS[0] if name=='raw-on' else MODELS[1];c=OUT/'capture'/source/model/'capture'
                pred=torch.from_numpy(np.stack([exr(c/records[i]['files'][e]['beauty']) for e in EYES])).cuda();prev=None
            assert torch.isfinite(pred).all()
            for reference in (REFS if name in MODELS else ('mean',)):
                for e,eye in enumerate(EYES):
                    row=dict(model=name,reference=reference,eye=eye,frame=i,**pair_scores(pred,cur[reference],maps[e],e,scale,regions=reference=='mean'))
                    if name in MODELS:
                        row.update(image_scores(pred[e],cur[reference][e],net));row.update(temporal(pred,prev,cur[reference],prevref[reference],tmaps[e],e,scale));row.update(noise[e])
                    rows.append(row)
            if not pilot and name in MODELS and i in ([v[len(v)//2] for v in WINDOWS[trajectory].values()] if windows else (30,60,90,119)):
                from PIL import Image
                for e,eye in enumerate(EYES):
                    m=maps[e];d=display(pred[e])-display(warp(pred[1-e],m));r=display(cur['mean'][e])-display(warp(cur['mean'][1-e],m))
                    for label,a in (('prediction',d),('reference',r),('residual',d-r)):
                        save_array(folder/f'{name}-{i}-{eye}-{label}.npy',a.cpu().numpy())
                        z=(a.abs().mean(0)/.1).clamp(0,1);rgb=torch.stack((z,torch.zeros_like(z),1-z),-1);rgb[~m['valid']]=.5
                        Image.fromarray((rgb.cpu().numpy()*255+.5).astype(np.uint8)).save(folder/f'{name}-{i}-{eye}-{label}.png')
                    save_array(folder/f'{name}-{i}-{eye}-mask.npy',m['valid'].cpu().numpy())
        write(dest,rows);print('metrics saved',trajectory,spp,i,flush=True)
        if cache is not None:
            artifacts=[str(p) for p in folder.glob(f'*-{i}-*') if p.is_file()]
            write(cache,dict(rows=str(dest),artifacts=artifacts))
    rows=[r for i in frames for r in read(folder/f'frame-{i:06d}.json')]
    summary=aggregate(rows);gate=acceptance(rows,summary)
    result=dict(numerical_complete=True,frames=frames,models=summary,reference_acceptance=gate,protocol_version=2,spp=spp,asinh_scale=scale,per_frame_metric_dir=str(folder))
    if os.environ.get('VR_REFERENCE_VIEW'):
        result.update(protocol_version='2.1-incremental',spp=None,reference_view=read(os.environ['VR_REFERENCE_VIEW']),reference_view_path=os.environ['VR_REFERENCE_VIEW'])
    if windows:
        segments={}
        for label,indices in WINDOWS[trajectory].items():
            subset=[r for r in rows if r['frame'] in indices]
            models=aggregate(subset);check=acceptance(subset,models)
            segments[label]=dict(frames=indices,models=models,reference_acceptance=check)
        failures=[dict(f,segment=label,segment_frames=part['frames']) for label,part in segments.items()
                  for f in part['reference_acceptance']['failures']]
        result.update(protocol_version=VERSION,segments=segments,
                      reference_acceptance=dict(passed=not failures,failures=failures,noise_floor_limit=.05,
                      noise_ratios=[r for part in segments.values() for r in part['reference_acceptance']['noise_ratios']]))
    write(folder/'summary.json',result);return result

if __name__=='__main__':
    with torch.inference_mode():calculate(sys.argv[1],int(sys.argv[2]),'--pilot' in sys.argv)
