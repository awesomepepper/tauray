from common import *
Pair=WCPair
MODEL_ID=WarpConcatOIDN.model_id
import itertools,copy,inspect

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(20261010)
    mono,info=base.build_model('mono-ft');net=Pair()
    assert Path(inspect.getfile(WarpConcatOIDN)).resolve()==OUT/'code/warp_concat.py'
    assert MODEL_REGISTRY[MODEL_ID] is Pair
    for k,v in mono.state_dict().items():
        new=net.network.state_dict()[k]
        if k in ('enc_conv0.weight','dec_conv1a.weight'):
            assert torch.equal(v,new[:,:v.shape[1]]) and torch.count_nonzero(new[:,v.shape[1]:])==0
        else:assert torch.equal(v,new),k
    sample=read(BASE/'config/train-on.json')['samples'][0]
    cap=read('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json')['samples']
    camera=next(r['cameras']['left'] for r in cap if r['scene']==sample['capture_scene'])
    cameras=dict(left=copy.deepcopy(camera),right=copy.deepcopy(camera))
    h,w=64,80;d=torch.full((2,1,h,w),.98)
    geo=direct_geometry(d,cameras)
    assert bool((geo['mask']==1).all()),float(geo['mask'].mean())
    x=torch.rand(1,2,9,h,w);joined=warp_inputs(x,geo['grid'][None],geo['mask'][None])
    yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    identity=torch.stack(((xx+.5)*2/w-1,(yy+.5)*2/h-1),-1)
    identity_pixel_error=float(((geo['grid']-identity)*torch.tensor([w/2,h/2])).abs().max())
    assert identity_pixel_error<1e-4
    assert torch.allclose(joined[:,:,9:18],x.flip(1),atol=5e-5,rtol=0)
    # Analytic pixel displacement for a parallel stereo camera on a frontoparallel plane.
    ip=torch.tensor(camera['inverse_projection']).reshape(4,4).T
    v=ip@torch.tensor([0.,0.,.98,1.]);depth=float(-v[2]/v[3])
    proj=torch.tensor(camera['projection']).reshape(4,4).T
    shift=3.;baseline=shift*2*depth/(float(proj[0,0])*w)
    pose=torch.tensor(camera['inverse_view']).reshape(4,4).T
    right=pose.clone();right[:3,3]+=pose[:3,0]*baseline
    cams=copy.deepcopy(cameras);cams['right']['inverse_view']=right.T.flatten().tolist()
    moved=direct_geometry(d,cams)
    expected=geo['grid'].clone();expected[0,:,:,0]-=2*shift/w;expected[1,:,:,0]+=2*shift/w
    valid=moved['mask'][:,0].bool()
    assert (moved['grid'][valid]-expected[valid]).abs().max()<2e-4
    # Foreground occlusion and background invalidation.
    occluded=d.clone();occluded[1,:,:,:w//2]=.8
    og=direct_geometry(occluded,cameras)
    assert float(og['mask'][0,0,:,2:w//2-2].mean())==0
    background=d.clone();background[1]=1.
    assert direct_geometry(background,cameras)['mask'].sum()==0
    nan=geo['grid'][None].clone();nan[:]=float('nan')
    invalid=warp_inputs(x,nan,geo['mask'][None]);assert torch.isfinite(invalid).all() and invalid[:,:,9:].count_nonzero()==0
    # Verify image-domain and source-coordinate augmentation commute with warp.
    original=warp_inputs(x,moved['grid'][None],moved['mask'][None])
    for flags in itertools.product((False,True),repeat=3):
        vf,hf,tr=flags
        xx=torch.from_numpy(base.spatial(x.numpy(),*flags).copy())
        gg=base.spatial(moved['grid'].numpy(),*flags,grid=True).copy()
        if hf:gg[...,0]*=-1
        if vf:gg[...,1]*=-1
        if tr:gg=gg[...,::-1].copy()
        mm=torch.from_numpy(base.spatial(moved['mask'].numpy(),*flags).copy())
        out=warp_inputs(xx,torch.from_numpy(gg)[None],mm[None])
        ref=torch.from_numpy(base.spatial(original.numpy(),*flags).copy())
        assert torch.allclose(out,ref,atol=3e-5,rtol=0),flags
    mono=mono.cuda().eval();net=net.cuda().eval();x=x.cuda();g={k:v[None].cuda() for k,v in moved.items()}
    with torch.no_grad():
        expected=mono(x.flatten(0,1)).reshape(1,2,3,h,w);actual=net(x,g)
        maximum=float((expected-actual).abs().max());assert torch.allclose(actual,expected,atol=2e-5,rtol=2e-5),maximum
        swapped=net(x.flip(1),{k:v.flip(1) for k,v in g.items()})
        assert torch.allclose(swapped,actual.flip(1),atol=2e-5,rtol=2e-5)
    net.train();opt=torch.optim.Adam(net.parameters(),lr=5e-5);opt.zero_grad()
    net(x,g).square().mean().backward()
    for p,start in ((net.network.enc_conv0.weight,9),(net.network.dec_conv1a.weight,73)):
        assert torch.isfinite(p.grad).all() and p.grad[:,start:].abs().sum()>0
    opt.step()
    assert net.network.enc_conv0.weight[:,9:].count_nonzero()>0 and net.network.dec_conv1a.weight[:,73:].count_nonzero()>0
    assert info['exact_load'] and info['official_tensor_count']==32
    write(OUT/'audits/model-check-wc.json',dict(complete=True,skipped=0,official=info,model_file=inspect.getfile(WarpConcatOIDN),
        registry=MODEL_ID,fp32_initial_max_abs=maximum,exact_weight_mapping=True,new_connections_gradient_update=True,
        identity_warp=True,identity_pixel_error=identity_pixel_error,known_disparity_pixels=3,occlusion_rejected=True,background_rejected=True,nan_sanitized=True,
        augmentation_cases=8,eye_swap=True,extra_parameters=8640,geometry_model_source=record(OUT/'code/warp_concat.py')))
    print('MODEL_CHECK_PASSED',maximum,flush=True)

if __name__=='__main__':main()
