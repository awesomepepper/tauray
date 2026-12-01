from bench_common import *
@t.inference_mode()
def main():
    setup();d=Path('/data2/syq/stereo-oidn-iterative-opt-20261101/live/v4-modern-hall-p00-before')
    with np.load(d/'raw-aovs.npz') as z:a={k:t.from_numpy(z[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in z}
    pipe=Pipeline(*a['color'].shape[-2:]);q=pipe.quality(a,read(d/'cameras.json'),'modern-hall','p00')
    write(P/'screen.json',q);print(q,flush=True);assert q['passed']
if __name__=='__main__':main()
