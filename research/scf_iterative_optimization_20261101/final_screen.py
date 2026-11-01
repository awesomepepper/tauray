from exp_common import *
import copy
from types import SimpleNamespace
packaged=module('packaged_geometry',R/'research/stereo_oidn/stereo_oidn/inference_geometry.py')
cam=module('camera_regular',P/'camera.py')
pinned=module('camera_pinned',P/'camera_pinned.py')
vismod=module('vis_screen',P/'visibility.py')

@t.inference_mode()
def main():
    setup();results=[]
    inputs=[('bathroom-fixture',Path('/data2/syq/stereo-oidn-prep-opt-20261021/full-raw.npz'),Path('/data2/syq/stereo-oidn-prep-opt-20261021/full-cameras.json'))]
    for scene in ('modern-hall','staircase','bathroom2'):
        d=P/'live'/f'v4-{scene}-p00-before';inputs.append((scene,d/'raw-aovs.npz',d/'cameras.json'))
    for name,raw,cp in inputs:
        data=np.load(raw);a={k:t.from_numpy(data[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in data}
        cameras=json.loads(cp.read_text());h,w=a['color'].shape[-2:]
        p=prep.OptimizedPrep(h,w,True,512,4,True);cam.update(p,cameras)
        args=(a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        ref=p.conf(*args);row={'scene':name,'visibility':{}}
        for version in ('_v4','_b64','_b256','_fp32'):
            v=vismod.Visibility(P/f'libvisibility{version}.so');out=v(*args);delta=(out-ref).abs()
            row['visibility'][version]=dict(maximum=float(delta.max()),rmse=float(delta.square().mean().sqrt()),over_1e4=int((delta>1e-4).sum()),support_mismatch=int(((out>0)!=(ref>0)).sum()),timing=r.prior.timed(lambda:v(*args)))
        packagev=packaged.Visibility(P/'repo-build/libvisibility.so')
        v4=vismod.Visibility(P/'libvisibility_v4.so')
        assert t.equal(packagev(*args),v4(*args))
        invalid=list(args);invalid[0]=a['depth'].clone();invalid[1]=a['flat_normal'].clone();invalid[3]=a['key'].clone()
        invalid[0][:,0,2,2:26:4]=t.tensor([float('nan'),float('inf'),-1,0,1,.5],device='cuda')
        invalid[1][:,:,6,2:26:4]=0;invalid[3][1,:,10,2:26:4]=-123456
        ir=p.conf(*invalid);io=packagev(*invalid);delta=(ir-io).abs()
        row['visibility_invalid']=dict(maximum=float(delta.max()),support_mismatch=int(((ir>0)!=(io>0)).sum()))
        assert row['visibility_invalid']['maximum']<1e-4 and row['visibility_invalid']['support_mismatch']==0
        # Projective views force the generic footprint path; compare reference.
        fallback=list(args);fallback[5]=p.iv64.clone();fallback[5][:,3,0]=.00001
        fr=p.conf(*fallback);fo=packagev(*fallback);delta=(fr-fo).abs()
        row['fallback']=dict(maximum=float(delta.max()),support_mismatch=int(((fr>0)!=(fo>0)).sum()))
        assert row['fallback']['maximum']<1e-4 and row['fallback']['support_mismatch']==0
        q=prep.OptimizedPrep(h,w,True,512,4,True)
        packaged.update_camera(q,cameras,async_copy=True,preserve_gpu_midpoint=False)
        assert all(t.equal(getattr(p,k),getattr(q,k)) for k in ('ip','iv','cp','cv','ip64','iv64','pv64'))
        storage=q.camera_storage
        row['camera_regular']=r.prior.timed(lambda:cam.update(p,cameras))
        row['camera_pinned']=r.prior.timed(lambda:packaged.update_camera(q,cameras,async_copy=True,storage=storage,preserve_gpu_midpoint=False))
        changed=copy.deepcopy(cameras)
        for eye in changed:
            pose=np.asarray(changed[eye]['inverse_view']).reshape(4,4).T.copy();pose[:3,3]+=[.01,-.02,.03]
            changed[eye]['inverse_view']=pose.T.reshape(-1).tolist();changed[eye]['view']=np.linalg.inv(pose).T.reshape(-1).tolist()
        cam.update(p,changed);packaged.update_camera(q,changed,async_copy=True,storage=storage,preserve_gpu_midpoint=False)
        assert all(t.equal(getattr(p,k),getattr(q,k)) for k in ('ip','iv','cp','cv','ip64','iv64','pv64'))
        # Retain invalid-depth behavior and feature/raw sampling distinction.
        d=a['depth'][None,:,:,2::4,2::4].clone();d[:,:,:,:1,:6]=t.tensor([float('nan'),float('inf'),-1,0,1,.5],device='cuda')
        ga=(d,p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        gr=prep.sparse_geometry(*ga);go=packaged.Geometry(P/'repo-build/libgeometry.so')(*ga)
        row['geometry_invalid']=dict(maximum=[float((x-y).abs().max()) for x,y in zip(gr,go)],valid_mismatch=int((gr[1]!=go[1]).sum()))
        assert row['geometry_invalid']['valid_mismatch']==0 and row['geometry_invalid']['maximum'][0]<1e-4
        results.append(row);write(P/'final-screen.json',results);print(name,{k:(v['timing']['median'],v['support_mismatch'],v['maximum']) for k,v in row['visibility'].items()},flush=True)
        del a,ref,p,q; t.cuda.empty_cache()
    print('PASS package, camera async/dynamic, fallback and invalid geometry',flush=True)
if __name__=='__main__':main()
