"""Image metrics, explicitly custom geometric diagnostics, and per-eye video JOD."""
import sys,functools,math
from common import *
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
import lpips
os.environ['TORCH_HOME']=str(OUT/'cache/torch')

def tensor(path):return torch.from_numpy(np.load(path)).cuda()
def matrix(cam,k):return torch.tensor(cam[k],device='cuda',dtype=torch.float64).reshape(4,4).T
def world(depth,cam,x,y):
    q=torch.stack((2*(x+.5)/W-1,1-2*(y+.5)/H,depth,torch.ones_like(depth))).double()
    v=matrix(cam,'inverse_view')@matrix(cam,'inverse_projection')@q.reshape(4,-1)
    return (v[:3]/v[3:4]).reshape(3,*depth.shape)

def warp(residual,source,target,scam,tcam):
    # Nearest-pixel warp: same fixed mapping for predicted and reference residuals.
    # Return coverage and disocclusion/FOV masks separately from other rejection.
    yy,xx=torch.meshgrid(torch.arange(H,device='cuda',dtype=torch.float64),torch.arange(W,device='cuda',dtype=torch.float64),indexing='ij')
    d=target['depth'][0];sd=source['depth'][0];tw=world(d,tcam,xx,yy)
    footprint=(world(d,tcam,xx+1,yy)-tw).norm(dim=0).maximum((world(d,tcam,xx,yy+1)-tw).norm(dim=0))
    clip=(matrix(scam,'projection')@matrix(scam,'view'))@torch.cat((tw,torch.ones_like(d)[None])).reshape(4,-1)
    ndc=(clip[:3]/clip[3:4]).reshape(3,H,W)
    px=((ndc[0]+1)*.5*W).nan_to_num(-1);py=((1-ndc[1])*.5*H).nan_to_num(-1)
    ix=px.floor().long().clamp(0,W-1);iy=py.floor().long().clamp(0,H-1)
    inside=(px>=0)&(px<W)&(py>=0)&(py<H)&(clip[3].reshape(H,W)>0)&(ndc[2]>=0)&(ndc[2]<1)
    sw=world(sd[iy,ix],scam,ix,iy)
    tvalid=torch.isfinite(d)&(d>=0)&(d<1)&torch.isfinite(tw).all(0)
    svalid=torch.isfinite(sd[iy,ix])&(sd[iy,ix]>=0)&(sd[iy,ix]<1)
    keys=(target['key']==source['key'][:,iy,ix]).all(0)
    n=F.normalize(target['flat_normal'],dim=0);sn=F.normalize(source['flat_normal'][:,iy,ix],dim=0)
    close=(sw-tw).norm(dim=0)<=1.5*footprint.clamp_min(1e-8)
    valid=tvalid&inside&svalid&keys&((n*sn).sum(0)>=.95)&close
    newly=tvalid&((~inside)|(inside&svalid&(ndc[2]>sd[iy,ix]+1e-5)))
    return residual[:,iy,ix],valid,newly,tvalid

def geometry(folder,frame):
    out=[]
    for eye in EYES:
        files=frame['files'][eye];p=folder/files['surface_key'];b=p.read_bytes();offset=struct.unpack_from('<I',b,12)[0]
        out.append(dict(depth=torch.from_numpy(exr(folder/files['depth'])).cuda(),flat_normal=torch.from_numpy(exr(folder/files['flat_normal'])).cuda(),key=torch.from_numpy(np.frombuffer(b,np.int32,offset=offset).reshape(H,W,2).transpose(2,0,1).copy()).cuda()))
    return out

def rms(x,mask):
    if not mask.any():return None
    return float(x[:,mask].double().square().mean().sqrt())

def summarize(rows):
    out={}
    for key in ('psnr','ssim','lpips_vgg','hdr_rmse','hdr_relative_rmse','stereo_residual_rmse','stereo_valid_fraction','temporal_residual_rmse','temporal_valid_fraction','newly_visible_rmse','newly_visible_fraction'):
        eyes=[]
        for e in EYES:
            values=[r[key] for r in rows if r['eye']==e and r.get(key) is not None]
            eyes.append(float(np.mean(values)) if values else None)
        if all(v is not None for v in eyes):
            out[key]=dict(left=eyes[0],right=eyes[1],mean=float(np.mean(eyes)),worse_eye=min(eyes) if key in ('psnr','ssim') else max(eyes))
    return out

def video_quality(trajectory,name):
    import pyfvvdp
    from pyfvvdp.fvvdp_display_model import fvvdp_display_photo_eotf,fvvdp_display_geometry
    from pyfvvdp.video_source import fvvdp_video_source_dm
    photo=fvvdp_display_photo_eotf(100,contrast=1000,EOTF='sRGB',E_ambient=0)
    cam=read(OUT/'capture'/trajectory/name/'capture/manifest.json')['frames'][0]['cameras']['left']
    p=np.array(cam['projection']).reshape(4,4,order='F')
    fov=math.degrees(math.atan((1-p[0,2])/p[0,0])-math.atan((-1-p[0,2])/p[0,0]))
    geom=fvvdp_display_geometry((W,H),fov_horizontal=fov)
    metric=pyfvvdp.fvvdp(display_photometry=photo,display_geometry=geom,foveated=False,device=torch.device('cuda'),quiet=True)
    class Source(fvvdp_video_source_dm):
        def __init__(self,eye):super().__init__(photo,'sRGB');self.eye=eye
        def get_frames_per_second(self):return 90
        def get_video_size(self):return H,W,len(MEASURE)
        @functools.lru_cache(maxsize=2*len(MEASURE))
        def load(self,frame,reference):
            p=(OUT/'reference'/trajectory if reference else OUT/'predictions'/trajectory/name)/f'{MEASURE[frame]:06d}.npy'
            a=np.load(p,mmap_mode='r')[self.eye].copy();return torch.from_numpy(a)
        def get(self,frame,device,reference):
            rgb=display(self.load(frame,reference).to(device));L=self.dm_photometry.forward(rgb)
            return sum(L[i:i+1]*self.color_to_luminance[i] for i in range(3))[None,:,None]
        def get_test_frame(self,frame,device):return self.get(frame,device,False)
        def get_reference_frame(self,frame,device):return self.get(frame,device,True)
    scores=[]
    for eye in range(2):
        checkpoint=OUT/'metrics'/trajectory/f'{name}-jod-{EYES[eye]}.json'
        if checkpoint.exists():
            saved=read(checkpoint);assert saved['frames']==MEASURE
            scores.append(saved['score']);continue
        print('JOD start',trajectory,name,EYES[eye],flush=True)
        source=Source(eye)
        score,_=metric.predict_video_source(source);scores.append(float(score))
        source.load.cache_clear()
        write(checkpoint,dict(score=float(score),frames=MEASURE,package='pyfvvdp 1.2.2',unix=time.time()))
        print('JOD complete',trajectory,name,EYES[eye],float(score),flush=True)
    return dict(left=scores[0],right=scores[1],mean=float(np.mean(scores)),worse_eye=min(scores),package='pyfvvdp 1.2.2',model_version=metric.version,pixels_per_degree=float(geom.get_ppd()),fov_horizontal_deg=fov,fps=90,peak_cd_m2=100,contrast=1000,ambient_lux=0,foveated=False,temporal_padding='replicate',display_assumption='synthetic; not measured headset photometry; no binocular/comfort interpretation')

def previews(trajectory,name):
    import imageio_ffmpeg
    from PIL import Image
    folder=OUT/'visuals'/trajectory;folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{name}-stereo-90hz.mp4'
    if path.exists():
        try:
            if imageio_ffmpeg.count_frames_and_secs(str(path))[0]==len(MEASURE):return
        except Exception:pass
    temporary=folder/f'{name}-stereo-90hz.partial.mp4'
    writer=imageio_ffmpeg.write_frames(str(temporary),(W*2,H),fps=90,codec='libx264',quality=None,output_params=['-preset','fast','-crf','18'])
    writer.send(None)
    try:
        for i in MEASURE:
            path=(OUT/'reference'/trajectory if name=='reference' else OUT/'predictions'/trajectory/name)/f'{i:06d}.npy'
            a=display(tensor(path)).cpu().numpy()
            image=np.ascontiguousarray((np.concatenate([a[0],a[1]],axis=2).transpose(1,2,0)*255+.5).astype(np.uint8));writer.send(image)
            if i in (30,60,90,119):
                Image.fromarray(image).save(folder/f'{name}-{i:03d}-stereo.png')
                Image.fromarray(image[H//2-256:H//2+256,W//2-256:W//2+256]).save(folder/f'{name}-{i:03d}-left-center-crop.png')
    finally:writer.close()
    assert imageio_ffmpeg.count_frames_and_secs(str(temporary))[0]==len(MEASURE)
    temporary.replace(path)

def main():
    trajectory=sys.argv[1];pilot='--pilot' in sys.argv;frames=[30,60,90,119] if pilot else MEASURE
    torch.set_num_threads(4)
    if '--previews' in sys.argv:
        for name in (*MODELS,'reference'):previews(trajectory,name)
        return
    net=None
    folder=OUT/'metrics'/trajectory;folder.mkdir(parents=True,exist_ok=True)
    summary_path=folder/('pilot-summary.json' if pilot else 'summary.json')
    previous=read(summary_path) if summary_path.exists() else {}
    summaries={}
    with torch.inference_mode():
        for name in MODELS:
            rows_path=folder/(f'{name}-pilot-rows.json' if pilot else f'{name}-rows.json')
            rows=read(rows_path) if rows_path.exists() else []
            completed={i for i in frames if {r['eye'] for r in rows if r['frame']==i}==set(EYES)}
            assert len(rows)==2*len(completed),'Partial or duplicate frame records'
            capture=OUT/'capture'/trajectory/name/'capture';manifest={f['frame']:f for f in read(capture/'manifest.json')['frames']}
            for i in frames:
                if i in completed:continue
                if net is None:net=lpips.LPIPS(net='vgg',version='0.1').eval().cuda()
                pred=tensor(OUT/'predictions'/trajectory/name/f'{i:06d}.npy');ref=tensor(OUT/'reference'/trajectory/f'{i:06d}.npy')
                pd=display(pred);rd=display(ref);res=pd-rd
                noise=read(OUT/'reference'/trajectory/f'{i:06d}.json')['estimated_reference_noise_hdr_rmse']
                geo=None if pilot else geometry(capture,manifest[i])
                if not pilot:
                    prev=display(tensor(OUT/'predictions'/trajectory/name/f'{i-1:06d}.npy'))-display(tensor(OUT/'reference'/trajectory/f'{i-1:06d}.npy'))
                    pg=geometry(capture,manifest[i-1])
                for e,eye in enumerate(EYES):
                    mse=float(res[e].double().square().mean());hdr=float((pred[e]-ref[e]).double().square().mean().sqrt())
                    row=dict(model=name,frame=i,eye=eye,psnr=-10*math.log10(max(mse,1e-20)),ssim=float(structural_similarity(pd[e].cpu().numpy().transpose(1,2,0),rd[e].cpu().numpy().transpose(1,2,0),data_range=1,channel_axis=2,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)),lpips_vgg=float(net(pd[e:e+1],rd[e:e+1],normalize=True)),hdr_rmse=hdr,hdr_relative_rmse=hdr/float(ref[e].double().square().mean().sqrt()),reference_noise_hdr_rmse=noise[e],estimated_noise_to_model_mse_ratio=(noise[e]/max(hdr,1e-20))**2)
                    if not pilot:
                        warped,valid,_,_=warp(res[1-e],geo[1-e],geo[e],manifest[i]['cameras'][EYES[1-e]],manifest[i]['cameras'][eye])
                        row.update(stereo_residual_rmse=rms(res[e]-warped,valid),stereo_valid_fraction=float(valid.float().mean()))
                        if i in (30,60,90,119):
                            save_array(folder/f'{name}-{i}-{eye}-stereo-residual.npy',(res[e]-warped).cpu().numpy());save_array(folder/f'{name}-{i}-{eye}-stereo-valid.npy',valid.cpu().numpy())
                            from PIL import Image
                            for label,image in (('prediction',pd),('reference',rd)):
                                other,_,_,_=warp(image[1-e],geo[1-e],geo[e],manifest[i]['cameras'][EYES[1-e]],manifest[i]['cameras'][eye])
                                difference=image[e]-other
                                save_array(folder/f'{name}-{i}-{eye}-stereo-{label}-difference.npy',difference.cpu().numpy())
                                heat=(difference.abs().mean(0)/.1).clamp(0,1)
                                rgb=torch.stack((heat,torch.zeros_like(heat),1-heat),-1)
                                rgb[~valid]=.5
                                Image.fromarray((rgb.cpu().numpy()*255+.5).astype(np.uint8)).save(folder/f'{name}-{i}-{eye}-stereo-{label}-difference.png')
                        warped,valid,newly,tvalid=warp(prev[e],pg[e],geo[e],manifest[i-1]['cameras'][eye],manifest[i]['cameras'][eye])
                        row.update(temporal_residual_rmse=rms(res[e]-warped,valid),temporal_valid_fraction=float(valid.float().mean()),newly_visible_rmse=rms(res[e],newly),newly_visible_fraction=float(newly.float().mean()),other_rejected_fraction=float((tvalid&~valid&~newly).float().mean()))
                    rows.append(row)
                write(rows_path,rows)
                print('metrics',trajectory,name,i,flush=True)
            summaries[name]=summarize(rows)
            summaries[name]['reference_noise_to_model_mse_ratio_max']=max(r['estimated_noise_to_model_mse_ratio'] for r in rows)
            summaries[name]['reference_noise_warning']=summaries[name]['reference_noise_to_model_mse_ratio_max']>.1
            if not pilot:
                old=previous.get('models',{}).get(name,{})
                if previous.get('frames')==len(frames) and 'fovvideovdp_jod' in old:
                    summaries[name]['fovvideovdp_jod']=old['fovvideovdp_jod']
                else:summaries[name]['fovvideovdp_jod']=video_quality(trajectory,name)
            write(folder/('pilot-summary.json' if pilot else 'summary.json'),dict(complete=len(summaries)==len(MODELS),models=summaries,pilot=pilot,frames=len(frames),diagnostic_protocol='sRGB residual (prediction-reference), full-resolution nearest-neighbor geometric warp; valid depth, same surface key, normal cosine>=0.95, world-distance<=1.5 pixel footprints; disocclusion/FOV reported separately; custom diagnostics, not standard VR comfort metrics'))

if __name__=='__main__':main()
