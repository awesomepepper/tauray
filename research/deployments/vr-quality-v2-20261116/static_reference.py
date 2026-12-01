"""Pool independent equal-pose references in linear HDR, using CPU only."""
from common import *

def main():
    dest=OUT/'reference/static';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    old=OUT.parent/'vr-two-model-quality-20261115'
    frames=read(OUT/'capture/static/h16-lsd-on/capture/manifest.json')['frames']
    assert len({json.dumps(f['cameras'],sort_keys=True) for f in frames})==1
    cmd=read(OUT/'capture/static/h16-lsd-on/command.json')['argv']
    assert not read(Path(cmd[-1])).get('animations',[])
    groups=[np.zeros((2,3,H,W),np.float64) for _ in range(2)];records=[];seeds=set()
    for i in MEASURE:
        p=old/'reference/static'/f'{i:06d}.npy';meta=read(p.with_suffix('.json'))
        assert meta['total_spp']==1024 and not seeds.intersection(meta['seeds']);seeds.update(meta['seeds'])
        a=np.load(p);assert a.shape==(2,3,H,W) and np.isfinite(a).all()
        groups[(i-30)%2]+=a
        records.append(dict(frame=i,path=str(p),sha256=sha(p),seeds=meta['seeds']))
        write(dest/'progress.json',dict(completed=len(records),total=90,unix=time.time()))
    a,b=[(x/45).astype(np.float32) for x in groups]
    save_array(dest/'split0.npy',a);save_array(dest/'split1.npy',b);save_array(dest/'mean.npy',(a+b)*.5)
    write(dest/'complete.json',dict(complete=True,total_spp=92160,split_spp=46080,frames=90,distinct_seeds=len(seeds),method='linear HDR mean, interleaved independent 45-frame splits; same reference reused at all time steps',sources=records))
    print('Static pooled references complete: 92160 spp',flush=True)

if __name__=='__main__':main()
