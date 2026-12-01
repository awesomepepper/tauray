"""Versioned, reference-corrected binocular metrics on shared geometry."""
from common import *
import torch
import torch.nn.functional as F
import legacy_metrics as old
from collections import OrderedDict
_GEOMETRY=OrderedDict()
_REFERENCES=OrderedDict()
_VIEW=None

def load(p):return torch.from_numpy(np.load(p)).cuda()
def lum(a):return .2126*a[0]+.7152*a[1]+.0722*a[2]
def transform(a,scale):return torch.asinh(lum(a)/scale)
def reference_dir(trajectory,spp):return OUT/'reference'/trajectory/('pooled' if trajectory=='static' else f'spp{spp}')
def reference_frame_dir(trajectory,spp,i):
    global _VIEW
    if os.environ.get('VR_REFERENCE_VIEW'):
        if _VIEW is None:_VIEW=read(os.environ['VR_REFERENCE_VIEW'])
        assert _VIEW['trajectory']==trajectory
        return Path(_VIEW['frames'][str(i)]['directory'])
    if trajectory=='static':
        return OUT/'reference/static' if spp==92160 else OUT/'reference/static'/f'spp{spp}'/'000030'
    return reference_dir(trajectory,spp)/f'{i:06d}'
def refs(trajectory,spp,i):
    d=reference_frame_dir(trajectory,spp,i)
    key=str(d)
    if key not in _REFERENCES:
        _REFERENCES[key]={k:load(d/f'{k}.npy') for k in ('mean','split0','split1')}
    _REFERENCES.move_to_end(key)
    while len(_REFERENCES)>2:_REFERENCES.popitem(last=False)
    return _REFERENCES[key]
def manifest(trajectory):
    p=OUT/'capture'/trajectory/'h16-lsd-on/capture'
    return p,{f['frame']:f for f in read(p/'manifest.json')['frames']}
def geometry(folder,frame):
    key=(str(folder),'static' if folder.parent.parent.name=='static' else frame['frame'])
    if key in _GEOMETRY:
        _GEOMETRY.move_to_end(key);return _GEOMETRY[key]
    values=old.geometry(folder,frame)
    for e,eye in enumerate(EYES):values[e]['material']=torch.from_numpy(exr(folder/frame['files'][eye]['material'])).cuda()
    _GEOMETRY[key]=values
    while len(_GEOMETRY)>2:_GEOMETRY.popitem(last=False)
    return values

def mapping(source,target,scam,tcam):
    h,w=target['depth'].shape[-2:]
    assert (h,w)==(H,W)
    yy,xx=torch.meshgrid(torch.arange(h,device='cuda',dtype=torch.float64),torch.arange(w,device='cuda',dtype=torch.float64),indexing='ij')
    d=target['depth'][0];sd=source['depth'][0];tw=old.world(d,tcam,xx,yy)
    fp=(old.world(d,tcam,xx+1,yy)-tw).norm(dim=0).maximum((old.world(d,tcam,xx,yy+1)-tw).norm(dim=0))
    clip=(old.matrix(scam,'projection')@old.matrix(scam,'view'))@torch.cat((tw,torch.ones_like(d)[None])).reshape(4,-1)
    ndc=(clip[:3]/clip[3:4]).reshape(3,h,w)
    px=((ndc[0]+1)*.5*w).nan_to_num(-1);py=((1-ndc[1])*.5*h).nan_to_num(-1)
    bx=(px-.5).floor().long();by=(py-.5).floor().long();fx=px-(bx+.5);fy=py-(by+.5)
    tv=torch.isfinite(d)&(d>=0)&(d<1)&torch.isfinite(tw).all(0)
    inside=(bx>=0)&(by>=0)&(bx+1<w)&(by+1<h)&(clip[3].reshape(h,w)>0)&(ndc[2]>=0)&(ndc[2]<1)
    valid=tv&inside;tn=F.normalize(target['flat_normal'],dim=0)
    for dx,dy,weight in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        ix=(bx+dx).clamp(0,w-1);iy=(by+dy).clamp(0,h-1)
        sw=old.world(sd[iy,ix],scam,ix,iy)
        good=torch.isfinite(sd[iy,ix])&(sd[iy,ix]>=0)&(sd[iy,ix]<1)
        good&=(target['key']==source['key'][:,iy,ix]).all(0)
        good&=(tn*F.normalize(source['flat_normal'][:,iy,ix],dim=0)).sum(0)>=.95
        good&=(sw-tw).norm(dim=0)<=1.5*fp.clamp_min(1e-8)
        valid&=good|(weight<=1e-6)
    ix=px.floor().long().clamp(0,w-1);iy=py.floor().long().clamp(0,h-1)
    screen=(px>=0)&(px<w)&(py>=0)&(py<h)&(clip[3].reshape(h,w)>0)&(ndc[2]>=0)&(ndc[2]<1)
    newly=tv&((~screen)|(screen&(sd[iy,ix]<1)&(ndc[2]>sd[iy,ix]+1e-5)))
    boundary=torch.zeros_like(tv)
    key=target['key']
    boundary[:,1:]|=(key[:,:,1:]!=key[:,:,:-1]).any(0);boundary[:,:-1]|=(key[:,:,:-1]!=key[:,:,1:]).any(0)
    boundary[1:]|=(key[:,1:]!=key[:,:-1]).any(0);boundary[:-1]|=(key[:,:-1]!=key[:,1:]).any(0)
    view=old.matrix(tcam,'view')@torch.cat((tw,torch.ones_like(d)[None])).reshape(4,-1);z=-view[2].reshape(h,w)
    regions={'boundary':valid&boundary,'interior':valid&~boundary,'z_lt_d':valid&(z<FOCUS_DISTANCE*.99),'z_eq_d':valid&(z>=FOCUS_DISTANCE*.99)&(z<=FOCUS_DISTANCE*1.01),'z_gt_d':valid&(z>FOCUS_DISTANCE*1.01),'roughness_lt_0_3':valid&(target['material'][1]<.3),'roughness_ge_0_3':valid&(target['material'][1]>=.3)}
    return dict(grid=torch.stack((ndc[0],-ndc[1]),-1).float()[None],valid=valid,newly=newly,target_valid=tv,regions=regions)

def warp(a,m):return F.grid_sample(a[None].float(),m['grid'],mode='bilinear',padding_mode='zeros',align_corners=False)[0]
def moments(x,y,mask):
    x=x[mask].double();y=y[mask].double();n=x.numel()
    return dict(n=n,sx=float(x.sum()),sy=float(y.sum()),sxx=float(x.square().sum()),syy=float(y.square().sum()),sxy=float((x*y).sum()),sd2=float((x-y).square().sum()))
def finish_moments(q):
    n=q['n']
    if not n:return dict(bce_asinh=None,nbi_asinh=None,rho_asinh=None,common_mode_asinh=None)
    energy=q['sxx']+q['syy'];vx=max(0,q['sxx']-q['sx']**2/n);vy=max(0,q['syy']-q['sy']**2/n)
    rho=(q['sxy']-q['sx']*q['sy']/n)/np.sqrt(vx*vy) if vx*vy>1e-24 else None
    return dict(bce_asinh=q['sd2']/n,nbi_asinh=q['sd2']/energy if energy>1e-20 else None,rho_asinh=float(np.clip(rho,-1,1)) if rho is not None else None,common_mode_asinh=(energy+2*q['sxy'])/n)
def mse(a,mask):return float(a[:,mask].double().square().mean()) if mask.any() else None
def pair_scores(pred,ref,m,e,scale,regions=True):
    other=1-e;wp=warp(pred[other],m);wr=warp(ref[other],m)
    x=transform(pred[e],scale)-transform(ref[e],scale);y=transform(wp,scale)-transform(wr,scale)
    q=moments(x,y,m['valid']);result=finish_moments(q)
    result.update(moments=q,bce_linear_rgb=mse((pred[e]-ref[e])-(wp-wr),m['valid']),stereo_difference_mse=mse((display(pred[e])-display(ref[e]))-(display(wp)-display(wr)),m['valid']),valid_fraction=float(m['valid'].float().mean()))
    if regions:result['regions']={k:dict(count=int(v.sum()),**finish_moments(moments(x,y,v))) for k,v in m['regions'].items()}
    return result
def noise_stereo(a,b,m,e,scale):
    x=(transform(a[e],scale)-transform(b[e],scale))*.5
    y=(transform(warp(a[1-e],m),scale)-transform(warp(b[1-e],m),scale))*.5
    return finish_moments(moments(x,y,m['valid']))['bce_asinh']
def temporal(pred,prev,ref,rprev,m,e,scale):
    wp=warp(prev[e],m);wr=warp(rprev[e],m)
    x=(transform(pred[e],scale)-transform(ref[e],scale))-(transform(wp,scale)-transform(wr,scale))
    rgb=(display(pred[e])-display(ref[e]))-(display(wp)-display(wr))
    return dict(temporal_asinh_mse=mse(x[None],m['valid']),temporal_residual_mse=mse(rgb,m['valid']),temporal_valid_count=int(m['valid'].sum()),temporal_valid_fraction=float(m['valid'].float().mean()),newly_visible_fraction=float(m['newly'].float().mean()),newly_visible_mse=mse(display(pred[e])-display(ref[e]),m['newly']))
def noise_temporal(a,b,ap,bp,m,e,scale):
    return noise_temporal_components(a,b,ap,bp,m,e,scale)['total']
def noise_temporal_components(a,b,ap,bp,m,e,scale):
    current=transform(a[e],scale)-transform(b[e],scale)
    previous=transform(warp(ap[e],m),scale)-transform(warp(bp[e],m),scale)
    return dict(total=mse((.5*(current-previous))[None],m['valid']),current=mse((.5*current)[None],m['valid']),previous=mse((.5*previous)[None],m['valid']))
def ensure_scale():
    path=OUT/'asinh-scale.json'
    if path.exists():return read(path)['scale']
    folder,frames=manifest('static');f=frames[30];g=geometry(folder,f);ref=load(OUT/'reference/static/mean.npy');values=[]
    for e in range(2):
        m=mapping(g[1-e],g[e],f['cameras'][EYES[1-e]],f['cameras'][EYES[e]])
        y=lum(ref[e]);values.append(y[m['valid']&(y>0)])
    scale=max(float(torch.cat(values).median()),1e-6)
    write(path,dict(scale=scale,method='median positive reference luminance on shared valid stereo pixels; static pooled reference; frozen for all trajectories and methods',reference=sha(OUT/'reference/static/mean.npy')))
    return scale
