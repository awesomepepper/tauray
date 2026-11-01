from exp_common import *
vmod=module('visibility_candidate',P/'visibility.py')
@t.inference_mode()
def main():
    setup();data=np.load('/data2/syq/stereo-oidn-prep-opt-20261021/full-raw.npz')
    a={k:t.from_numpy(data[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in data}
    cameras=json.loads(Path('/data2/syq/stereo-oidn-prep-opt-20261021/full-cameras.json').read_text())
    h,w=a['color'].shape[-2:];p=prep.OptimizedPrep(h,w,True,512,4,True);p.cameras(cameras)
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--version',default='');aargs=ap.parse_args()
    v=vmod.Visibility(P/f'libvisibility{aargs.version}.so')
    args=(a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
    ref=p.conf(*args);out=v(*args);delta=(out-ref).abs()
    result=dict(maximum=float(delta.max()),rmse=float(delta.square().mean().sqrt()),over_1e4=int((delta>1e-4).sum()),support_mismatch=int(((out>0)!=(ref>0)).sum()),elements=ref.numel())
    for name,fn in [('base',p.conf),('cuda',v)]:
        for _ in range(6):fn(*args)
        result[name]=r.prior.timed(lambda:fn(*args))
    write(P/f'visibility-screen{aargs.version}.json',result);print(result,flush=True)
if __name__=='__main__':main()
