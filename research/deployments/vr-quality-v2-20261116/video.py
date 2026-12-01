"""Full 90-frame video metrics, split-reference sensitivity, CPU-only previews."""
import sys,functools,math
from common import *
import torch
from core import reference_frame_dir
def reference_path(t,spp,i,kind):
    return reference_frame_dir(t,spp,i)/f'{kind}.npy'
def jod(t,spp):
    import pyfvvdp
    from pyfvvdp.fvvdp_display_model import fvvdp_display_photo_eotf,fvvdp_display_geometry
    from pyfvvdp.video_source import fvvdp_video_source_dm
    torch.set_num_threads(4)
    folder=(OUT/'video-metrics-adaptive'/t/os.environ['VR_ADAPTIVE_TAG']) if os.environ.get('VR_ADAPTIVE_TAG') else OUT/'video-metrics'/t/f'spp{spp}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():return read(folder/'summary.json')
    photo=fvvdp_display_photo_eotf(100,contrast=1000,EOTF='sRGB',E_ambient=0)
    cam=read(OUT/'capture'/t/MODELS[0]/'capture/manifest.json')['frames'][0]['cameras']['left'];p=np.array(cam['projection']).reshape(4,4,order='F')
    fov=math.degrees(math.atan((1-p[0,2])/p[0,0])-math.atan((-1-p[0,2])/p[0,0]));geom=fvvdp_display_geometry((W,H),fov_horizontal=fov)
    model_filter=os.environ.get('VR_VIDEO_MODEL')
    eye_filter=os.environ.get('VR_VIDEO_EYE')
    result={}
    class Source(fvvdp_video_source_dm):
        def __init__(self,name,eye,kind):super().__init__(photo,'sRGB');self.name=name;self.eye=eye;self.kind=kind
        def get_frames_per_second(self):return 90
        def get_video_size(self):return H,W,len(MEASURE)
        @functools.lru_cache(maxsize=2*len(MEASURE))
        def get(self,frame,device,reference):
            i=MEASURE[frame];path=reference_path(t,spp,i,self.kind) if reference else OUT/'predictions'/t/self.name/f'{i:06d}.npy'
            rgb=display(torch.from_numpy(np.load(path,mmap_mode='r')[self.eye].copy()).to(device));L=self.dm_photometry.forward(rgb)
            v=sum(L[c:c+1]*self.color_to_luminance[c] for c in range(3))[None,:,None]
            if frame%15==0:print('JOD frame',self.name,self.eye,self.kind,frame,reference,flush=True)
            return v
        def get_test_frame(self,frame,device):return self.get(frame,device,False)
        def get_reference_frame(self,frame,device):return self.get(0 if t=='static' else frame,device,True)
    with torch.inference_mode():
        for name in MODELS:
            if model_filter and name!=model_filter:continue
            result[name]={}
            for kind in ('mean','split0','split1'):
                scores=[]
                for e,eye in enumerate(EYES):
                    if eye_filter and eye!=eye_filter:continue
                    dest=folder/f'{name}-{kind}-{eye}.json'
                    if dest.exists():
                        saved=read(dest);assert saved['frame_indices']==MEASURE
                        scores.append(saved['jod']);continue
                    status('video_metric',trajectory=t,spp=spp,model=name,reference=kind,eye=eye)
                    metric=pyfvvdp.fvvdp(display_photometry=photo,display_geometry=geom,foveated=False,device=torch.device('cuda'),quiet=True)
                    source=Source(name,e,kind);score,_=metric.predict_video_source(source);source.get.cache_clear();scores.append(float(score))
                    write(dest,dict(jod=float(score),frames=len(MEASURE),frame_indices=MEASURE,fps=90,reference=kind,model_version=metric.version,ppd=float(geom.get_ppd()),fov_horizontal=fov,peak_cd_m2=100,contrast=1000,ambient_lux=0,foveated=False,temporal_padding='replicate',synthetic_display=True))
                    del metric,source;torch.cuda.empty_cache()
                if eye_filter:continue
                result[name][kind]=dict(left=scores[0],right=scores[1],mean=float(np.mean(scores)),worse_eye=min(scores))
    if eye_filter:return
    failures=[dict(model=n,eye=e,split_difference=abs(result[n]['split0'][e]-result[n]['split1'][e])) for n in MODELS for e in EYES if abs(result[n]['split0'][e]-result[n]['split1'][e])>.05]
    effects={k:result[MODELS[0]][k]['mean']-result[MODELS[1]][k]['mean'] for k in ('mean','split0','split1')}
    s=dict(complete=True,models=result,reference_stable=not failures,split_reference_jod_tolerance=.05,failures=failures,comparison=dict(h16_minus_mono=effects,reference_sensitivity=abs(effects['split0']-effects['split1']),resolvable_under_reference_check=abs(effects['mean'])>abs(effects['split0']-effects['split1']) and effects['split0']*effects['split1']>0))
    if os.environ.get('VR_REFERENCE_VIEW'):s.update(reference_view=read(os.environ['VR_REFERENCE_VIEW']),reference_view_path=os.environ['VR_REFERENCE_VIEW'])
    write(folder/'summary.json',s);return s

def previews(t,spp):
    import imageio_ffmpeg
    from PIL import Image
    torch.set_num_threads(4)
    folder=OUT/'visuals-adaptive'/t/os.environ['VR_ADAPTIVE_TAG'] if os.environ.get('VR_ADAPTIVE_TAG') else OUT/'visuals'/t
    folder.mkdir(parents=True,exist_ok=True)
    for name in (*MODELS,'reference'):
        path=folder/f'{name}.mp4';mark=path.with_suffix('.json')
        if mark.exists() and read(mark).get('complete'):continue
        temporary=folder/f'{name}.partial.mp4'
        writer=imageio_ffmpeg.write_frames(str(temporary),(W*2,H),fps=90,codec='libx264',quality=None,output_params=['-preset','fast','-crf','18']);writer.send(None)
        try:
            for i in MEASURE:
                p=reference_path(t,spp,i,'mean') if name=='reference' else OUT/'predictions'/t/name/f'{i:06d}.npy'
                a=display(torch.from_numpy(np.load(p))).numpy();im=np.ascontiguousarray((np.concatenate([a[0],a[1]],axis=2).transpose(1,2,0)*255+.5).astype(np.uint8));writer.send(im)
                if i in (30,60,90,119):
                    Image.fromarray(im).save(folder/f'{name}-{i}.png')
                    for e,eye in enumerate(EYES):
                        x=e*W+W//2;Image.fromarray(im[H//2-256:H//2+256,x-256:x+256]).save(folder/f'{name}-{i}-{eye}-crop.png')
        finally:writer.close()
        n,seconds=imageio_ffmpeg.count_frames_and_secs(str(temporary));assert n==len(MEASURE)
        temporary.replace(path);write(mark,dict(complete=True,frames=n,seconds=seconds,spp=None if os.environ.get('VR_REFERENCE_VIEW') else spp,reference_view=os.environ.get('VR_REFERENCE_VIEW')))
        print('Video exported',t,name,flush=True)

if __name__=='__main__':
    if '--previews' in sys.argv:previews(sys.argv[1],int(sys.argv[2]))
    else:jod(sys.argv[1],int(sys.argv[2]))
