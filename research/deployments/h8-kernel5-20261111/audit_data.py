"""Check frozen manifest IDs and content hashes, without importing controllers."""
from common import *
import concurrent.futures,collections

def main():
    snap=ROOT/'repo/research/migrations/selected_training_live_20261111'
    inventory=read(snap/'inventory.json');records={v['original']:v for v in inventory['files']}
    expected={}
    def add(p):
        p=Path(p);old='/'+str(p.relative_to(DEPLOY))
        row=records[old];assert p.is_file(),p
        expected[str(p)]=row['sha256']
    data=Dataset();index=data.index
    old_ids=[s['id'] for s in read(snap/'sources/data2/syq/stereo-oidn-official-six-20260919/config/train-on.json')['samples']]
    assert [s['id'] for s in data.samples]==old_ids and len(set(old_ids))==192
    assert set(s['scene'] for s in data.samples)==set(base.FAMILIES)
    cohorts={'train':data.samples}
    for layer,n in [('kitchen',32),('oldnoise',24),('newnoise',24),('newpose',24)]:
        p,_=cohort(layer);cohorts[layer]=read(p)['samples'];assert len(cohorts[layer])==n
        orig=snap/'sources'/p.relative_to(DEPLOY)
        assert [s['id'] for s in cohorts[layer]]==[s['id'] for s in read(orig)['samples']]
    for label,samples in cohorts.items():
        assert all(s['reuse']=='on' for s in samples)
        for s in samples:
            for field in ('sample_archive','static_archive','geometry_archive'):add(s[field]['path'])
            gd=parent.CACHE/index[s['id']]['key']
            for field in ('grid','valid','center_depth','visibility'):add(gd/f'8_{field}.npy')
            if label=='train':
                d=base.CACHE/'states'/s['capture_scene']
                for name in (s['id']+'.npy','target.npy','complete.json'):add(d/name)
    # Every original trunk file in our frozen snapshot is byte-identical.
    copied={}
    for p in (RUN/'code/stereo_oidn').glob('*.py'):
        original=PARENT.parent/'code/stereo_oidn'/p.name
        if p.name not in ('kernel5.py','scf_kernel_head.py'):
            assert sha(p)==sha(original),p;copied[str(p)]=sha(p)
    def check(item):
        p,h=item;assert sha(p)==h,p
        if p.endswith('.npy'):
            a=np.load(p,mmap_mode='r')
            assert np.isfinite(a).all(),p
        return p
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(check,expected.items()),1):
            if i%100==0:print('VERIFIED',i,len(expected),flush=True)
    # Dataset class is the copied parent implementation, including its augmentation.
    shapes=[]
    for epoch,i in [(1,0),(2,1),(3,2),(4,3),(5,4),(10,5)]:
        data.epoch=epoch;a=data[i];assert a['input'].shape[:2]==(2,9);assert a['input'].shape[-2:] in ((1760,1680),(1680,1760))
        shapes.append(dict(epoch=epoch,index=i,shape=list(a['input'].shape)))
    write(RUN/'audits/data.json',dict(complete=True,files=expected,verified_files=len(expected),finite_npy=True,cohort_sizes={k:len(v) for k,v in cohorts.items()},sample_ids={k:[s['id'] for s in v] for k,v in cohorts.items()},copied_parent_code=copied,augmentation_cases=shapes))
    print('DATA AUDIT PASSED',len(expected),flush=True)
if __name__=='__main__':main()
