"""Same live renderer protocol, paired quality on identical raw AOVs at frame14.
Uninstrumented frames16..45 are the latency result; frames46..65 stage events.
"""
from exp_common import *
import argparse,socket,array,time
camera=module('camera_candidate',P/'camera.py')
vismod=module('vis_candidate',P/'visibility.py')
geommod=module('geom_candidate',P/'geometry.py')
bridge=prep.ref.bridge
class Meter:
    def __init__(self,enabled=False):self.enabled=enabled;self.events=[]
    def run(self,name,fn,*args):
        if not self.enabled:return fn(*args)
        a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
        a.record();v=fn(*args);b.record();self.events.append((name,a,b));return v
    def values(self):return {n:a.elapsed_time(b) for n,a,b in self.events}
class Pipeline:
    def __init__(self,h,w):
        self.p=prep.OptimizedPrep(h,w,True,512,4,True)
        self.native=r.Native(prep.PU);self.front=prior.front.Front(self.native.g['PU_NORM_SCALE'],True)
        self.net=old.model();self.ad=adapter(self.net,self.native)
        self.vis=vismod.Visibility(P/os.environ.get('VIS_LIBRARY','libvisibility_v3.so'))
        self.geom=geommod.Geometry(P/'libgeometry.so')
    def prepare(self,a,cameras,variant,m):
        p=self.p
        if variant=='before':
            p.camera_key=None;m.run('prepare.camera',p.cameras,cameras);vf=p.conf;gf=p.geom
        else:
            m.run('prepare.camera',camera.update,p,cameras);vf=self.vis;gf=self.geom
        v=m.run('prepare.visibility',vf,a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        grid,valid,z=m.run('prepare.geometry',gf,a['depth'][None,:,:,2::4,2::4],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        g=old.SCFGeometry({4:old.SCFLevel(grid,valid,z,v)},(p.h,p.w),center_size=(p.h,p.w+1024))
        color=m.run('prepare.clean',p.clean,a['color']);exposure=m.run('prepare.exposure',self.front.exposure,color)
        x=m.run('prepare.pu_pack',self.front.pack,color,a['albedo'],a['normal'],exposure)
        return x,exposure,g
    def forward(self,p,m):
        ev=[t.cuda.Event(enable_timing=True) for _ in range(10)] if m.enabled else None
        with t.autocast('cuda',dtype=t.float16):out=self.ad(p[0],p[2],ev)
        if ev is not None:m.events.extend(('network.'+k,ev[i],ev[i+1]) for i,k in enumerate(old.NAMES))
        return out
    def quality(self,a,cameras,scene,pose):
        manifest,_=old.c.cohort('kitchen' if scene=='kitchen' else 'oldnoise')
        sample=next(s for s in old.read(manifest)['samples'] if s['scene']==scene and s['pose_id']==pose)
        rec=sample['static_archive'];assert old.sha(rec['path'])==rec['sha256']
        # Match actual renderer matrices to the frozen reference identity.
        index=old.read(old.c.OUT/'geometry-index.json')['samples'][sample['id']]
        identity=old.read(index['ready']['path'])['identity']['cameras'] if 'ready' in index else None
        if identity is not None:
            assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
        with np.load(rec['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
        b=self.prepare(a,cameras,'before',Meter());o=self.prepare(a,cameras,'after',Meter())
        assert t.equal(b[0],o[0]) and t.equal(b[1],o[1])
        yb=self.forward(b,Meter());yo=self.forward(o,Meter())
        bm=e.per_eye(yb,target,b[1]);om=e.per_eye(yo,target,o[1])
        bg=b[2].levels[4];og=o[2].levels[4]
        diff={k:float((getattr(bg,k)-getattr(og,k)).abs().max()) for k in ('grid','valid','center_depth','visibility')}
        return dict(passed=r.prior.quality(om,bm),before=bm,after=om,geometry_max=diff,
                    valid_mismatch=int((bg.valid!=og.valid).sum()),visibility_support_mismatch=int(((bg.visibility>0)!=(og.visibility>0)).sum()),
                    target=rec,camera_identity_checked=identity is not None)
@t.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--scene',required=True);ap.add_argument('--pose',required=True);ap.add_argument('--variant',choices=['before','after'],required=True)
    args=ap.parse_args();setup();out=Path(args.output)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(args.socket);os.chmod(args.socket,0o600);server.listen(1)
    conn,_=server.accept();conn.settimeout(1200);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
    fds=array.array('i')
    for lev,kind,v in anc:
        if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
    assert len(fds)==1
    file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
    assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
    external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');assert buffer.data_ptr()==external.pointer.value
    a=bridge.unpack(buffer,h,w);pipe=Pipeline(h,w);bridge.send(conn,{'ok':True})
    write(out/'metadata.json',dict(checkpoint=old.CHECKSUM,variant=args.variant,vis_library=os.environ.get('VIS_LIBRARY','libvisibility_v3.so'),size=[h,w],python=sys.executable,torch=t.__version__))
    frame=0
    with (out/'worker.jsonl').open('x') as log:
        while (request:=bridge.receive(file)) is not None:
            if frame==14:
                assert bool((a['color']>0).any()),'black render'
                if args.variant=='before' and args.pose=='p00' and args.scene in ('modern-hall','staircase','bathroom2'):
                    np.savez_compressed(out/'raw-aovs.npz',**{k:v.cpu().numpy() for k,v in a.items()})
                    write(out/'cameras.json',request['cameras'])
                quality=pipe.quality(a,request['cameras'],args.scene,args.pose);write(out/'quality.json',quality)
                assert quality['passed'],quality
            m=Meter(frame>=46);ev=[t.cuda.Event(enable_timing=True) for _ in range(4)];start=time.perf_counter()
            ev[0].record();p=pipe.prepare(a,request['cameras'],args.variant,m);ev[1].record()
            y=pipe.forward(p,m);ev[2].record()
            result=m.run('post.inverse',pipe.native.inverse,y[0],p[1])
            def finite():assert bool(t.isfinite(result).all())
            m.run('post.finite_check',finite);m.run('post.writeback',a['color'].copy_,result)
            ev[3].record();ev[3].synchronize()
            row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,prepare_gpu_ms=ev[0].elapsed_time(ev[1]),network_gpu_ms=ev[1].elapsed_time(ev[2]),inverse_write_gpu_ms=ev[2].elapsed_time(ev[3]),stages=m.values())
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();bridge.send(conn,{'ok':True,'frame':request['frame']});frame+=1
    conn.close();server.close()
if __name__=='__main__':main()
