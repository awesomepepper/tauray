from exp_common import *
live=module('live_diag',P/'live_worker.py')
camera=module('cpu_diag',P/'camera.py')
@t.inference_mode()
def main():
    setup();data=np.load(P/'diagnostic/raw-aovs.npz')
    a={k:t.from_numpy(data[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in data}
    cameras=json.loads((P/'diagnostic/cameras.json').read_text());h,w=a['color'].shape[-2:]
    pipe=live.Pipeline(h,w);p=pipe.p
    hybrid=module('camera_hybrid',P/'camera_hybrid.py')
    q=json.loads((P/'live/v4-living-room-p08-after/quality.json').read_text())
    with np.load(q['target']['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
    result=[];base=None
    for name,cam,vis,geo in [('base',0,0,0),('repeat',0,0,0),('camera',1,0,0),('visibility',0,1,0),('geometry',0,0,1),('camera_geometry',1,0,1),('all',1,1,1),('repeat_all',1,1,1),('hybrid',2,1,1)]:
        if cam==2:hybrid.update(p,cameras)
        elif cam:camera.update(p,cameras)
        else:p.camera_key=None;p.cameras(cameras)
        vf=pipe.vis if vis else p.conf;gf=pipe.geom if geo else p.geom
        v=vf(a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        grid,valid,z=gf(a['depth'][None,:,:,2::4,2::4],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        g=old.SCFGeometry({4:old.SCFLevel(grid,valid,z,v)},(h,w),center_size=(h,w+1024))
        color=p.clean(a['color']);exp=pipe.front.exposure(color);x=pipe.front.pack(color,a['albedo'],a['normal'],exp)
        y=pipe.forward((x,exp,g),live.Meter());metrics=e.per_eye(y,target,exp)
        if base is None:base=y.clone();bm=metrics
        diff=(y-base).float()
        row=dict(name=name,metrics=metrics,strict=r.prior.quality(metrics,bm),output_max=float(diff.abs().max()),output_rmse=float(diff.square().mean().sqrt()))
        result.append(row);print(row,flush=True)
    write(P/'diagnostic-quality-hybrid.json',result)
if __name__=='__main__':main()
