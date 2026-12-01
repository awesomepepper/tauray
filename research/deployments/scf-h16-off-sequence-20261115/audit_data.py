"""Verify archives, original official preprocessing, and native-scale geometry."""
from common import *
import concurrent.futures


def main():
    inventory=read(ROOT/'repo/research/migrations/selected_training_live_20261111/inventory.json')
    records={v['original']:v for v in inventory['files']}
    data=Dataset();cohorts={'train':data.samples};expected={};index=data.index
    for layer,n in [('kitchen',32),('oldnoise',24),('newnoise',24),('newpose',24)]:
        cohorts[layer]=read(cohort(layer)[0])['samples'];assert len(cohorts[layer])==n
    prior=read(ROOT/'outputs/scf-h1-lsd-on-20261111/audits/data.json')
    assert len(data.samples)==192 and set(s['scene'] for s in data.samples)==set(base.FAMILIES)
    for label,samples in cohorts.items():
        assert [s['id'].replace('__reuse-off','__reuse-on') for s in samples]==prior['sample_ids'][label]
        assert all(s['reuse']==REUSE for s in samples)
        for s in samples:
            for field in ('sample_archive','static_archive','geometry_archive'):
                q=s[field];expected[q['path']]=q['sha256']
            entry=index[s['id']];ready=parent.CACHE/entry['key']/'ready.json'
            expected[str(ready)]=entry['ready']['sha256'];info=read(ready)
            assert info['identity']['schema']=='scf-wide-canvas-v2' and info['identity']['padding_yx']==[0,512]
            if 'scales' in info['identity']:assert SCALE in info['identity']['scales']
            assert info['size']==[1760,1680] and info['center_size']==[1760,2704]
            for field in ('grid','valid','center_depth','visibility'):
                name=f'{SCALE}_{field}.npy';expected[str(ready.parent/name)]=info['files'][name]
            if label=='train':
                d=base.CACHE/'states'/s['capture_scene']
                complete=read(d/'complete.json');assert complete['complete']
                for name in (s['id']+'.npy','target.npy','complete.json'):
                    p=d/name;original='/'+str(p.relative_to(DEPLOY));expected[str(p)]=records[original]['sha256']
                    if name.endswith('.npy'):assert complete['arrays'][name]['sha256']==expected[str(p)]
    # Share only already verified immutable files across these three audits.
    memo_path=RUN.parent/'data-verification-cache.json'
    memo=read(memo_path) if memo_path.exists() else {}
    def check(item):
        p,h=item;stat=Path(p).stat();identity=[h,stat.st_size,stat.st_mtime_ns]
        if memo.get(p)!=identity:
            assert sha(p)==h,p
            if p.endswith('.npy'):assert np.isfinite(np.load(p,mmap_mode='r')).all(),p
        return p,identity
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,(p,identity) in enumerate(pool.map(check,expected.items()),1):
            memo[p]=identity
            if i%100==0:print('VERIFIED',REUSE,SCALE,i,len(expected),flush=True)
    write(memo_path,memo)
    for flags in ((False,False,False),(True,False,False),(False,True,False),(True,True,True)):
        g=load_geometry(data.samples[0],index,flags);size=(1680,1760) if flags[2] else (1760,1680)
        assert g[f'{SCALE}_grid'].shape==(2,size[0]//SCALE,size[1]//SCALE,2)
        assert all(v.dtype==torch.float32 for v in g.values())
        bundle=parent.geometry_bundle({k:v[None] for k,v in g.items()},size)
        assert bundle.schema=='scf-wide-canvas-v2' and set(bundle.levels)=={SCALE}
    write(RUN/'audits/data.json',dict(complete=True,reuse=REUSE,files=expected,verified_files=len(expected),
          finite_npy=True,cohort_sizes={k:len(v) for k,v in cohorts.items()},
          sample_ids={k:[s['id'] for s in v] for k,v in cohorts.items()},geometry_scale=SCALE,
          geometry_interpolated=False,canvas_padding_yx=[0,512]))
    print('DATA AUDIT PASSED',RUN.name,len(expected),flush=True)


if __name__=='__main__':main()
