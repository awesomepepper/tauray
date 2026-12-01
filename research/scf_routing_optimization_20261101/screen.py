"""Candidate-only tests; require an authorized checkpoint pause before GPU work."""
import sys,json,argparse,copy,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frontend_screen','/data2/syq/stereo-oidn-front-opt-20261029/screen.py')
front=importlib.util.module_from_spec(spec);spec.loader.exec_module(front)
r=front.r;torch=r.torch;e=r.e;old=r.old
sys.path.insert(0,str(P))
route_spec=importlib.util.spec_from_file_location('routing_candidate','/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn/stereo_oidn/inference_routing.py')
route_module=importlib.util.module_from_spec(route_spec);route_spec.loader.exec_module(route_module)
Routing=route_module.Routing
class Routed(old.Staged):
    def __call__(self,x,geo,events=None):
        def mark(i):
            if events is not None:events[i].record()
        b=x.shape[0];ch,cw=geo.center_size or geo.image_size;source=geo.levels[4]
        mark(0);f=self.fn_encode(x);features,local=f['pool2'],f['pool1'];mark(1)
        ratio=source.grid.new_tensor((cw/geo.image_size[1],ch/geo.image_size[0]))
        logits=self.fn_importance(source,features,ratio);mark(2)
        routed,support=self.splat_fn(features.flatten(0,1),source.grid.flatten(0,1),source.valid.flatten(0,1),logits,(ch//4,cw//4))
        routed=routed.reshape(b,2,48,ch//4,cw//4).to(features.dtype)
        support=support.reshape(b,2,1,ch//4,cw//4).to(features.dtype);mark(3)
        center,coverage=self.fn_fusion(routed,support);mark(4)
        center=self.fn_trunk(center);mark(5)
        returned=self.fn_gather(center,coverage,source.grid,source.valid,local.dtype);mark(6)
        joined=self.fn_join(returned,local);mark(7)
        decoded=self.fn_h2(joined);mark(8)
        output=self.fn_h1(decoded,f['input'].flatten(0,1));mark(9)
        return output.reshape(b,2,*output.shape[1:])
def adapter(net,native,routing,variant):
    a=r.adapter(net,native,'all');a.fn_encode=front.Encoder(r.prior.e.blocks.FusedBlocks(net.mono),True,True).encode
    if variant=='base':return a
    a.__class__=Routed
    a.splat_fn=routing.splat if variant in ('splat','both') else old.importance_splat
    if variant in ('gather','both'):a.fn_gather=routing.gather
    return a
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',default='kitchen');ap.add_argument('--pose',default='p00');ap.add_argument('--gather-mode',type=int,default=1);ap.add_argument('--packaged-wrapper',action='store_true');args=ap.parse_args()
    assert (P/'training-paused.json').exists(),'No GPU testing before pause authorization and checkpoint verification'
    old.setup();native=r.Native(r.prior.seven_prep.PU);routing=Routing(library=P/'librepo-routing.so',gather_mode=args.gather_mode)
    fp=front.Front(native.g['PU_NORM_SCALE'],True)
    x,g,exp,target,s=old.sample(args.scene,args.pose);net=old.model()
    with e.np.load(s['sample_archive']['path']) as z:raw={k:torch.from_numpy(z[k].copy()).cuda().float() for k in ('color','albedo','normal')}
    raw['color']=r.prior.seven_prep.clean_color(raw['color']);exp=fp.exposure(raw['color']);x=fp.pack(**raw,exposure=exp)
    out=dict(scene=args.scene,pose=args.pose,checkpoint=old.CHECKSUM,online_preparation='unchanged 20261029 frontend',gather_mode=args.gather_mode,variants={})
    with torch.autocast('cuda',dtype=torch.float16):
        base=adapter(net,native,routing,'base')
        for _ in range(6):ref=base(x,g)
        refmet=e.per_eye(ref,target,exp);out['reference']=refmet
        for name in ('base','splat','gather','both'):
            a=base if name=='base' else adapter(net,native,routing,name)
            if name=='both' and args.packaged_wrapper:a=route_module.H4RoutingForward(adapter(net,native,routing,'base'),routing)
            for _ in range(6):y=a(x,g)
            met=e.per_eye(y,target,exp);rows=[];events=[torch.cuda.Event(enable_timing=True) for _ in range(10)]
            for _ in range(10):
                a(x,g,events);events[-1].synchronize();rows.append([events[i].elapsed_time(events[i+1]) for i in range(9)])
            result=dict(metrics=met,quality_pass=r.prior.quality(met,refmet),timing=r.prior.timed(lambda:a(x,g)),stages={n:e.statistics.median(row[i] for row in rows) for i,n in enumerate(old.NAMES)},output_rmse=float((y.float()-ref.float()).square().mean().sqrt()))
            out['variants'][name]=result;print(name,result,flush=True)
    out['packaged_wrapper']=args.packaged_wrapper
    suffix='-packaged' if args.packaged_wrapper else ''
    (P/f'quality-{args.scene}-{args.pose}-g{args.gather_mode}{suffix}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
