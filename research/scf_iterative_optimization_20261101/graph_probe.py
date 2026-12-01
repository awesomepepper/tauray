from exp_common import *
camera=module('camera_pinned',P/'camera_pinned.py')
vismod=module('vis_candidate',P/'visibility.py');geommod=module('geom_candidate',P/'geometry.py')
class CachedRouting(route.H4RoutingForward):
    def __init__(self,a,routing,h,w):
        super().__init__(a,routing);self.ratio=t.tensor(((w+1024)/w,1.),device='cuda')
    def __call__(self,x,g):
        a=self.base;b=x.shape[0];ch,cw=g.center_size;source=g.levels[4]
        f=a.fn_encode(x);features,local=f['pool2'],f['pool1']
        logits=a.fn_importance(source,features,self.ratio)
        routed,support=self.routing.splat(features.flatten(0,1),source.grid.flatten(0,1),source.valid.flatten(0,1),logits,(ch//4,cw//4))
        center,coverage=a.fn_fusion(routed.reshape(b,2,48,ch//4,cw//4),support.reshape(b,2,1,ch//4,cw//4))
        center=a.fn_trunk(center);returned=self.routing.gather(center,coverage,source.grid,source.valid,local.dtype)
        y=a.fn_h1(a.fn_h2(a.fn_join(returned,local)),f['input'].flatten(0,1))
        return y.reshape(b,2,*y.shape[1:])
class GraphPipeline:
    def __init__(self,pipe,a,cameras):
        self.pipe=pipe;self.a=a;p=pipe.p
        camera.update(p,cameras);self.storage=p.camera_storage
        self.forward=CachedRouting(pipe.ad.base,pipe.ad.routing,p.h,p.w)
        stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(6):self.eager()
        t.cuda.current_stream().wait_stream(stream);t.cuda.synchronize()
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph):self.output=self.eager()
    def update_camera(self,cameras):camera.update(self.pipe.p,cameras,self.storage)
    def eager(self):
        p=self.pipe.p;a=self.a;pipe=self.pipe
        v=pipe.vis(a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        grid,valid,z=pipe.geom(a['depth'][None,:,:,2::4,2::4],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        g=old.SCFGeometry({4:old.SCFLevel(grid,valid,z,v)},(p.h,p.w),center_size=(p.h,p.w+1024))
        color=p.clean(a['color']);exp=pipe.front.exposure(color);x=pipe.front.pack(color,a['albedo'],a['normal'],exp)
        with t.autocast('cuda',dtype=t.float16):y=self.forward(x,g)
        return pipe.native.inverse(y[0],exp)
    def replay(self):self.graph.replay();return self.output
@t.inference_mode()
def main():
    setup();live=module('live_candidate',P/'live_worker.py')
    fixture=P/'live/v4-modern-hall-p00-before'
    raw=np.load(fixture/'raw-aovs.npz')
    a={k:t.from_numpy(raw[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in raw}
    cameras=json.loads((fixture/'cameras.json').read_text());h,w=a['color'].shape[-2:]
    pipe=live.Pipeline(h,w);graph=GraphPipeline(pipe,a,cameras)
    out=dict(eager=r.prior.timed(graph.eager),graph=r.prior.timed(graph.replay),changes=[])
    import copy
    for i,scale in enumerate((1.,.93,1.07)):
        a['color'].mul_(scale);changed=copy.deepcopy(cameras)
        for eye in ('left','right'):
            pose=np.asarray(changed[eye]['inverse_view']).reshape(4,4).T.copy();pose[0,3]+=.001*i
            changed[eye]['inverse_view']=pose.T.reshape(-1).tolist();changed[eye]['view']=np.linalg.inv(pose).T.reshape(-1).tolist()
        graph.update_camera(changed)
        ref=graph.eager().clone();actual=graph.replay();t.cuda.synchronize()
        delta=(ref-actual).float();record=dict(index=i,maximum=float(delta.abs().max()),rmse=float(delta.square().mean().sqrt()),relative=float(delta.norm()/ref.float().norm().clamp_min(1e-8)))
        record['passed']=bool(t.isfinite(actual).all()) and record['relative']<.001
        out['changes'].append(record)
    out['accepted']=all(v['passed'] for v in out['changes'])
    write(P/'graph-probe.json',out);print(out,flush=True)
if __name__=='__main__':main()
