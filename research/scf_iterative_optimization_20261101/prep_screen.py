from exp_common import *
import time,statistics
camera=module('candidate_camera',P/'camera.py')
@t.inference_mode()
def main():
    setup();data=np.load('/data2/syq/stereo-oidn-prep-opt-20261021/full-raw.npz')
    a={k:t.from_numpy(data[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in data}
    cameras=json.loads(Path('/data2/syq/stereo-oidn-prep-opt-20261021/full-cameras.json').read_text())
    h,w=a['color'].shape[-2:];p=prep.OptimizedPrep(h,w,True,512,4,True);q=prep.OptimizedPrep(h,w,True,512,4,True)
    def basecam():p.camera_key=None;p.cameras(cameras)
    def cpucam():camera.update(q,cameras)
    basecam();cpucam()
    out=dict(camera_difference={k:float((getattr(p,k)-getattr(q,k)).abs().max()) for k in ('ip','iv','cp','cv','ip64','iv64','pv64')})
    def geo(pr):return prep.sparse_geometry(a['depth'][None,:,:,2::4,2::4],pr.ip,pr.iv,pr.cp,pr.cv,pr.raw_xy,pr.feature_clip)
    cg=t.compile(prep.sparse_geometry,fullgraph=True,options={'triton.cudagraphs':False,'max_autotune':False})
    def compiled(pr):return cg(a['depth'][None,:,:,2::4,2::4],pr.ip,pr.iv,pr.cp,pr.cv,pr.raw_xy,pr.feature_clip)
    def vis(pr):return pr.conf(a['depth'],a['flat_normal'],a['material'],a['key'],pr.ip64,pr.iv64,pr.pv64,pr.xx,pr.yy)
    refg=geo(p);refv=vis(p)
    gmod=module('geometry_candidate',P/'geometry.py');cuda=gmod.Geometry(P/'libgeometry.so')
    def fused(pr):return cuda(a['depth'][None,:,:,2::4,2::4],pr.ip,pr.iv,pr.cp,pr.cv,pr.raw_xy,pr.feature_clip)
    for name,fn in [('camera_base',basecam),('camera_cpu',cpucam),('geometry_base',lambda:geo(p)),('geometry_compiled',lambda:compiled(p)),('geometry_cuda',lambda:fused(p)),('visibility_base',lambda:vis(p))]:
        for _ in range(5):fn()
        out[name]=r.prior.timed(fn);print(name,out[name]['median'],flush=True)
    for name,value in [('cpu_camera',geo(q)),('compiled',compiled(p)),('both',compiled(q)),('cuda',fused(p)),('cpu_cuda',fused(q))]:
        out[name]=dict(maximum=[float((u-v).abs().max()) for u,v in zip(refg,value)],valid_mismatch=int((refg[1]!=value[1]).sum()))
    out['visibility_camera_max']=float((refv-vis(q)).abs().max())
    write(P/'prep-screen-cuda.json',out);print(out,flush=True)
if __name__=='__main__':main()
