from common import *
import concurrent.futures

def main():
    snap=ROOT/'repo/research/migrations/selected_training_live_20261111'
    records={v['original']:v for v in read(snap/'inventory.json')['files']};expected={}
    data=Dataset();cohorts={'train':data.samples};index=data.index
    for layer,n in [('kitchen',32),('oldnoise',24),('newnoise',24),('newpose',24)]:
        path,_=cohort(layer);cohorts[layer]=read(path)['samples'];assert len(cohorts[layer])==n
    assert len(data.samples)==192 and set(s['scene'] for s in data.samples)==set(base.FAMILIES)
    prior=read(ROOT/'outputs/h8-kernel5-on-20261111/audits/data.json')
    for label,samples in cohorts.items():
        assert [s['id'] for s in samples]==prior['sample_ids'][label]
        assert all(s['reuse']=='on' for s in samples)
        for s in samples:
            for field in ('sample_archive','static_archive','geometry_archive'):
                q=s[field];expected[q['path']]=q['sha256']
            entry=index[s['id']];ready=parent.CACHE/entry['key']/'ready.json'
            expected[str(ready)]=entry['ready']['sha256'];info=read(ready)
            assert info['identity']['scales']==[1] and info['identity']['padding_yx']==[0,512]
            assert info['size']==[1760,1680] and info['center_size']==[1760,2704]
            assert set(info['files'])=={'1_'+f+'.npy' for f in ('grid','valid','center_depth','visibility')}
            for name,digest in info['files'].items():expected[str(ready.parent/name)]=digest
            if label=='train':
                d=base.CACHE/'states'/s['capture_scene']
                for name in (s['id']+'.npy','target.npy','complete.json'):
                    p=d/name;old='/'+str(p.relative_to(DEPLOY));expected[str(p)]=records[old]['sha256']
    def check(item):
        p,h=item;assert sha(p)==h,p
        if p.endswith('.npy'):
            a=np.load(p,mmap_mode='r');assert np.isfinite(a).all(),p
        return p
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(check,expected.items()),1):
            if i%100==0:print('VERIFIED',i,len(expected),flush=True)
    # H1 uses real full-resolution cache, never resized H8/H4 maps.
    for flags in ((False,False,False),(True,False,False),(False,True,False),(True,True,True)):
        g=load_geometry(data.samples[0],index,flags)
        size=(1680,1760) if flags[2] else (1760,1680)
        assert g['1_grid'].shape==(2,*size,2)
        assert all(v.dtype==torch.float32 for v in g.values())
        bundle=parent.geometry_bundle({k:v[None] for k,v in g.items()},size)
        assert bundle.schema=='scf-wide-canvas-v2' and set(bundle.levels)=={1}
    write(RUN/'audits/data.json',dict(complete=True,files=expected,verified_files=len(expected),finite_npy=True,cohort_sizes={k:len(v) for k,v in cohorts.items()},sample_ids={k:[s['id'] for s in v] for k,v in cohorts.items()},geometry_scale=1,geometry_interpolated=False,canvas_padding_yx=[0,512]))
    print('H1 DATA AUDIT PASSED',len(expected),flush=True)
if __name__=='__main__':main()
