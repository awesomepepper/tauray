"""Numerical, geometry, data and optimization gates; training scenes only."""
import importlib,itertools,time
from core import *

def numerical():
    torch.set_num_threads(4);plan=read(ROOT/'plan.json');checks=[]
    for name in ['model','loss','ssim','dataset','color','image','tza']:
        m=importlib.import_module(name);p=Path(m.__file__).resolve()
        assert p.parent==ROOT/'upstream/training'
        assert sha(p)==plan['upstream'][str(p.relative_to(ROOT))]
        checks.append(dict(module=name,path=str(p),sha256=sha(p)))
    from ssim import ms_ssim
    for dev in ['cpu','cuda:0','cuda:1']:
        objective=official_loss().to(dev);structure=objective.losses[1].msssim
        assert structure.win.shape[-1]==11 and torch.equal(structure.weights,torch.tensor([.2]*5,device=dev))
        torch.manual_seed(51);x=torch.rand(2,3,256,256,device=dev,requires_grad=True);y=torch.rand_like(x)
        a=objective(x,y);b=.16*torch.abs(x-y).mean()+.84*(1-ms_ssim(x,y,data_range=1.,weights=structure.weights))
        ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0]
        assert torch.allclose(a,b,atol=1e-7) and torch.allclose(ga,gb,atol=1e-8,rtol=1e-5)
        checks.append(dict(device=dev,official_loss=float(a.detach()),gradient_parity=True))
    mono,_=build_model('mono-ft');from stereo_oidn.models import OIDNBalancedUNet
    clone=OIDNBalancedUNet();clone.load_state_dict(mono.state_dict(),strict=True)
    mono=mono.cuda();clone=clone.cuda();x=torch.rand(2,9,256,256,device='cuda')
    with torch.no_grad():
        a=mono(x);b=clone(x);error=float((a-b).abs().max());assert torch.allclose(a,b,atol=1e-6,rtol=1e-5)
        right=x.clone();right[1]=torch.rand_like(right[1]);assert torch.equal(mono(right)[0],a[0])
    checks.append(dict(official_mono_graph_parity_max_abs=error,eye_independent=True))
    # Geometry identity and known displacement, all flip/transpose combinations.
    h,w=320,384;yy,xx=np.mgrid[:h,:w];grid=np.stack(((xx+.5)*2/w-1,(yy+.5)*2/h-1),-1).astype(np.float32)
    for dx,dy in [(0,0),(7,-4)]:
        arrays={k:np.ones((2,1,h,w),np.float32) for k in GEO_FIELDS if k not in ['eye_to_center_splat','center_to_eye_grid']}
        arrays['risk_mask'][:]=0
        displaced=grid+np.array([2*dx/w,2*dy/h],np.float32)
        arrays.update(eye_to_center_splat=np.stack([displaced]*2),center_to_eye_grid=np.stack([displaced]*2))
        for flags in itertools.product([False,True],repeat=3):
            g=transform_geometry(arrays,(32,48,240,248),flags)
            vf,hf,tr=flags;sy,sx=(248,240) if tr else (240,248)
            ty,tx=np.mgrid[:sy,:sx];ddx=-dx if hf else dx;ddy=-dy if vf else dy
            if tr:ddx,ddy=ddy,ddx
            expected=np.stack(((tx+ddx+.5)*2/256-1,(ty+ddy+.5)*2/256-1),-1)
            assert np.allclose(g['eye_to_center_splat'][0,:sy,:sx],expected,atol=1e-6)
            mask=g['eye_to_center_splat_mask'][0,0]
            assert not mask[sy:].any() and not mask[:,sx:].any()
            valid=(tx+ddx>=0)&(tx+ddx<=sx-1)&(ty+ddy>=0)&(ty+ddy<=sy-1)
            assert not mask[:sy,:sx][~valid].any()
    checks.append(dict(geometry_identity_displacement_flips_transpose_padding=True))
    for flags in itertools.product([False,True],repeat=3):
        g=full_geometry(arrays,flags);vf,hf,tr=flags
        oh,ow=(w,h) if tr else (h,w)
        ty,tx=np.mgrid[:oh,:ow];ddx=-dx if hf else dx;ddy=-dy if vf else dy
        if tr:ddx,ddy=ddy,ddx
        expected=np.stack(((tx+ddx+.5)*2/ow-1,(ty+ddy+.5)*2/oh-1),-1)
        assert np.allclose(g['eye_to_center_splat'][0],expected,atol=1e-6)
        inverse=(hf,vf,True) if tr else (vf,hf,False)
        recovered=full_geometry(g,inverse)
        assert all(np.array_equal(recovered[k],arrays[k]) for k in GEO_FIELDS)
    checks.append(dict(full_rectangular_geometry_all_transforms_exact_inverse=True))
    write(ROOT/'audits/numerical.json',dict(complete=True,checks=checks,torch=torch.__version__))
    print('NUMERICAL PASS',flush=True)

def legacy_crop_data_audit():
    torch.set_num_threads(4);plan=read(ROOT/'plan.json');pre=read(ROOT/'audits/preprocessing.json');assert pre['complete']
    ds=PairedDataset('off');coverage={s:[] for s in FAMILIES};parity=[]
    from dataset import TrainingDataset,get_dataset_channels
    for index,s in enumerate(ds.samples):
        d=CACHE/'states'/s['capture_scene'];done=read(d/'complete.json')
        assert sha(d/'complete.json')==pre['states_sha256'][s['capture_scene']]
        if s['seed']!=330001:continue
        # Eight deterministic random crops per state, measured without choosing
        # crops based on their quality or suppressing difficult/view-dependent areas.
        for epoch in range(1,9):
            ds.epoch=epoch;b=ds[index];g=b['geometry'];mask=g['eye_to_center_splat_mask'];ret=g['center_to_eye_mask']
            coverage[s['scene']].append(dict(splat=float(mask.mean()),return_mask=float(ret.mean()),safe=float(g['stereo_safe_mask'].mean())))
        if s['pose_id']!='p00':continue
        ds.epoch=1;b=ds[index]
        x=np.load(d/(s['id']+'.npy'),mmap_mode='r');y=np.load(d/'target.npy',mmap_mode='r')
        # Run the untouched official augmentation implementation for each eye
        # with the identical stream. Only pair association differs.
        ref=TrainingDataset.__new__(TrainingDataset);ref.tile_size=256;ref.max_padding=16;ref.samples=[('x','y')]
        ref.features=['hdr','alb','nrm'];ref.main_feature='hdr';ref.aux_features=['alb','nrm'];ref.clean_aux=False
        ref.channels=get_dataset_channels(ref.features);ref.all_channels=ref.channels;ref.num_main_channels=3
        for eye in range(2):
            ref.images={'x':(np.moveaxis(x[eye],0,-1),'hwc'),'y':(np.moveaxis(y[eye],0,-1),'hwc')}
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20260919+100000+index);a,t=ref[0]
            assert torch.equal(a,b['input'][eye]) and torch.equal(t,b['target'][eye]),(s['id'],eye)
        # Recompute the official preprocessing from authenticated HDR NPZ.
        with np.load(s['static_archive']['path'],allow_pickle=False) as z:target=z['target']
        e,eyes=pair_exposure(target);assert e==done['exposure']
        assert np.array_equal(official_color(target,e),y)
        with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
            assert np.array_equal(official_color(z['color'],e),x[:,:3])
            assert np.array_equal(np.clip(z['albedo'],0,1).astype(np.float16),x[:,3:6])
            assert np.array_equal((np.clip(z['normal'],-1,1)*.5+.5).astype(np.float16),x[:,6:9])
        parity.append(dict(scene=s['scene'],exact_official_augmentation_and_fp16_preprocess=True))
    summary={}
    for scene,vals in coverage.items():
        a=np.array([v['splat'] for v in vals]);b=np.array([v['return_mask'] for v in vals]);safe=np.array([v['safe'] for v in vals])
        summary[scene]=dict(crops=len(vals),splat_mean=float(a.mean()),return_mean=float(b.mean()),safe_mean=float(safe.mean()),
            empty_fraction=float(((a<.01)|(b<.01)).mean()),splat_p10=float(np.quantile(a,.1)))
        # Reject broad loss of correspondence; no test scene used to set policy.
        assert a.mean()>.7 and b.mean()>.7 and summary[scene]['empty_fraction']<.1,summary[scene]
    write(ROOT/'audits/data-geometry.json',dict(complete=True,coverage=summary,parity=parity,train_only=True))
    print('DATA GEOMETRY PASS',json.dumps(summary),flush=True)

def data_audit():
    torch.set_num_threads(4);pre=read(ROOT/'audits/preprocessing.json');assert pre['complete']
    ds=PairedDataset('off');coverage={s:[] for s in FAMILIES};parity=[]
    for index,s in enumerate(ds.samples):
        d=CACHE/'states'/s['capture_scene'];done=read(d/'complete.json')
        assert sha(d/'complete.json')==pre['states_sha256'][s['capture_scene']]
        if s['seed']!=330001:continue
        original={k:np.load(d/(k+'.npy'),mmap_mode='r') for k in GEO_FIELDS}
        # Every state checked, all eight orientations covered; no test data access.
        flags=list(itertools.product([False,True],repeat=3))[index//2%8]
        transformed=full_geometry(original,flags)
        vf,hf,tr=flags;inverse=(hf,vf,True) if tr else (vf,hf,False)
        recovered=full_geometry(transformed,inverse)
        assert all(np.array_equal(recovered[k],original[k]) for k in GEO_FIELDS)
        vals={k:float(original[k].mean()) for k in ['eye_to_center_splat_mask','center_to_eye_mask','stereo_safe_mask']}
        for k in vals:assert np.count_nonzero(original[k])==np.count_nonzero(transformed[k])
        coverage[s['scene']].append(vals)
        del transformed,recovered,original
        if s['pose_id']!='p00':continue
        b=ds[index];x=np.load(d/(s['id']+'.npy'),mmap_mode='r');y=np.load(d/'target.npy',mmap_mode='r')
        # Independent Torch oracle for the retained upstream channel/spatial/black ops.
        gen=torch.Generator().manual_seed(20260919+100000+index)
        color=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        xx=torch.from_numpy(x.copy())[:,color+[c+3 for c in color]+[c+6 for c in normal]]
        yy=torch.from_numpy(y.copy())[:,color]
        vf,hf,tr=[torch.rand((),generator=gen).item()<.5 for _ in range(3)]
        for axis,flag in [(-2,vf),(-1,hf)]:
            if flag:xx=xx.flip(axis);yy=yy.flip(axis)
        if tr:xx=xx.transpose(-1,-2);yy=yy.transpose(-1,-2)
        if torch.rand((),generator=gen).item()<.01:xx[:,:3]=0;yy[:]=0
        assert torch.equal(xx,b['input']) and torch.equal(yy,b['target'])
        expected=full_geometry({k:np.load(d/(k+'.npy'),mmap_mode='r') for k in GEO_FIELDS},(vf,hf,tr))
        assert all(np.array_equal(b['geometry'][k].numpy(),expected[k]) for k in GEO_FIELDS)
        with np.load(s['static_archive']['path'],allow_pickle=False) as z:target=z['target']
        e,eyes=pair_exposure(target);assert e==done['exposure']
        assert np.array_equal(official_color(target,e),y)
        with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
            assert np.array_equal(official_color(z['color'],e),x[:,:3])
            assert np.array_equal(np.clip(z['albedo'],0,1).astype(np.float16),x[:,3:6])
            assert np.array_equal((np.clip(z['normal'],-1,1)*.5+.5).astype(np.float16),x[:,6:9])
        parity.append(dict(scene=s['scene'],retained_augmentation_ops_exact=True,official_fp16_preprocess_exact=True))
        print('FULL FRAME DATA PASS',s['scene'],flush=True)
    summary={s:dict(states=len(v),original_mask_means={k:float(np.mean([a[k] for a in v])) for k in v[0]},
        original_correspondence_retention=1.0) for s,v in coverage.items()}
    assert all(len(v)==16 for v in coverage.values())
    write(ROOT/'audits/data-geometry.json',dict(complete=True,full_frame=True,coverage=summary,parity=parity,train_only=True,
        adaptations=['no random crop','no crop-linked zero padding','other official augmentation types retained and synchronized']))
    print('DATA GEOMETRY PASS',json.dumps(summary),flush=True)

def optimization():
    torch.set_num_threads(4);ds=PairedDataset('off');checks=[]
    for kind in MODELS:
        for reuse in ['off','on']:
            ds=PairedDataset(reuse);b=torch.utils.data.default_collate([ds[0]])
            device='cuda:0';x,y,g=to_device(b,device);x=x.float();y=y.float();net=PairNetwork(kind).to(device);objective=official_loss().to(device)
            if kind!='mono-ft':
                bundle=materialize_geometry_pyramid(GeometryBundle(**g))
                with torch.no_grad():
                    out,debug=net.network(x,bundle,return_debug=True)
                valid=debug.get('valid_mask');assert valid is not None and float(valid.mean())>0,'No effective stereo route'
                valid_fraction=float(valid.mean())
                del out,debug,valid,bundle
            else:valid_fraction=None
            before=state_hash(net);opt=torch.optim.Adam(net.parameters(),lr=2e-6)
            losses=[]
            for step in range(2):
                opt.zero_grad();pred=net(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1));loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
                opt.step();losses.append(float(loss.detach()))
            assert state_hash(net)!=before
            with torch.no_grad():
                fp32=net(x,g)
                with torch.autocast('cuda'):mixed=net(x,g)
                assert torch.isfinite(mixed).all()
                diff=float((fp32-mixed.float()).abs().mean());assert diff<.01,(kind,diff)
            checks.append(dict(kind=kind,reuse=reuse,losses=losses,fp32_mixed_mean_abs=diff,effective_stereo_valid=valid_fraction,updated=True))
            print('OPTIMIZATION PASS',checks[-1],flush=True)
            del net,opt,pred,loss,fp32,mixed,x,y,g,b;torch.cuda.empty_cache()
    write(ROOT/'audits/optimization.json',dict(complete=True,checks=checks))

def approve():
    for name in ['numerical','preprocessing','data-geometry','optimization']:assert read(ROOT/'audits'/(name+'.json'))['complete']
    results=[]
    for kind in MODELS:
        for reuse in ['off','on']:
            name=f'{kind}-{reuse}';d=ROOT/'smoke'/name;s=read(d/'status.json')
            for rel,h in read(d/'source.json').items():assert sha(ROOT/rel)==h,rel
            assert s['stage']=='complete' and s['epoch']==2 and s['step']==12
            assert min(s['optimizer_updates'])>0
            assert len(list((d/'checkpoints').glob('epoch-????.pth')))==2
            cp=torch.load(d/'checkpoints/epoch-0002.pth',map_location='cpu',weights_only=True)
            net=PairNetwork(kind);net.load_state_dict(cp['model_state'],strict=True)
            assert state_hash(net)==s['model_sha256'] and cp['initial_sha256']!=s['model_sha256']
            assert s['checkpoint_writer_rank']==0 and len({r['sha256'] for r in s['ranks']})==1
            results.append(s)
    files=list(ROOT.glob('*.py'))+list((ROOT/'code/stereo_oidn').glob('*.py'))+list((ROOT/'config').glob('*.json'))
    write(ROOT/'audits/approved.json',dict(complete=True,unix=time.time(),smoke=results,
        preprocessing_sha256=sha(ROOT/'audits/preprocessing.json'),code={str(p.relative_to(ROOT)):sha(p) for p in files}))
    print('ALL SIX FORMAL RUNS APPROVED',flush=True)

if __name__=='__main__':globals()[sys.argv[1]]()
