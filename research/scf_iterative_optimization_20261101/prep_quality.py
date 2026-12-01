from exp_common import *
camera=module('candidate_camera',P/'camera.py')
vismod=module('candidate_vis',P/'visibility.py')
@t.inference_mode()
def main():
    setup();raw=np.load('/data2/syq/stereo-oidn-prep-opt-20261021/full-raw.npz')
    a={k:t.from_numpy(raw[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in raw}
    cameras=json.loads(Path('/data2/syq/stereo-oidn-prep-opt-20261021/full-cameras.json').read_text())
    record=json.loads(Path('/data2/syq/stereo-oidn-prep-opt-20261021/quality-regression.json').read_text())['target']
    assert old.sha(record['path'])==record['sha256']
    with np.load(record['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
    h,w=a['color'].shape[-2:];p=prep.OptimizedPrep(h,w,True,512,4,True);q=prep.OptimizedPrep(h,w,True,512,4,True)
    p.cameras(cameras);camera.update(q,cameras)
    native=r.Native(prep.PU);front=prior.front.Front(native.g['PU_NORM_SCALE'],True)
    color=prep.clean_color(a['color']);exposure=front.exposure(color);x=front.pack(color,a['albedo'],a['normal'],exposure)
    compiled=t.compile(prep.sparse_geometry,fullgraph=True,options={'triton.cudagraphs':False,'max_autotune':False})
    cv1=vismod.Visibility(P/'libvisibility.so');cv2=vismod.Visibility(P/'libvisibility_v2.so')
    net=old.model();ad=adapter(net,native);out=dict(target=record,variants={})
    for name in ('base','cpu','compiled','vis_v1','vis_v2','all'):
        pr=q if name in ('cpu','all') else p
        vf=cv2 if name in ('vis_v2','all') else cv1 if name=='vis_v1' else pr.conf
        vis=vf(a['depth'],a['flat_normal'],a['material'],a['key'],pr.ip64,pr.iv64,pr.pv64,pr.xx,pr.yy)
        gf=compiled if name in ('compiled','all') else prep.sparse_geometry
        grid,valid,z=gf(a['depth'][None,:,:,2::4,2::4],pr.ip,pr.iv,pr.cp,pr.cv,pr.raw_xy,pr.feature_clip)
        g=old.SCFGeometry({4:old.SCFLevel(grid,valid,z,vis)},(h,w),center_size=(h,w+1024))
        with t.autocast('cuda',dtype=t.float16):
            for _ in range(6):y=ad(x,g)
        met=e.per_eye(y,target,exposure)
        if name=='base':ref=met;refg=g
        checks={k:float((getattr(g.levels[4],k)-getattr(refg.levels[4],k)).abs().max()) for k in ('grid','valid','center_depth','visibility')}
        rec=dict(metrics=met,quality_pass=r.prior.quality(met,ref),geometry=checks,valid_mismatch=int((valid!=refg.levels[4].valid).sum()))
        out['variants'][name]=rec;write(P/'prep-quality.json',out);print(name,rec,flush=True)
if __name__=='__main__':main()
