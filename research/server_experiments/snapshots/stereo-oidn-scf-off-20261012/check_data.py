"""Verify reuse of PA inputs/targets and exact paired augmentation, CPU only."""
from common import *
import itertools
def main():
    torch.set_num_threads(2);assert read(OUT/'geometry-index.json')['complete']
    old=base.PairedDataset('off');new=Dataset();assert old.samples==new.samples
    tested=[]
    for epoch,i in ((1,0),(2,1),(3,2),(4,3),(5,4),(10,5)):
        old.epoch=epoch;new.epoch=epoch;a=old[i];b=new[i]
        assert torch.equal(a['input'],b['input']) and torch.equal(a['target'],b['target'])
        tested.append(dict(epoch=epoch,index=i,shape=list(b['input'].shape)));del a,b
    # Projection augmentation must transform both domain and destination coordinates.
    index=new.index;s=new.samples[0];original=load_geometry(s,index)
    for flags in itertools.product((False,True),repeat=3):
        changed=load_geometry(s,index,flags);vf,hf,tr=flags
        for scale in (2,4):
            g=original[f'{scale}_grid'].numpy();expected=base.spatial(g,*flags,grid=True).copy()
            if hf:expected[...,0]*=-1
            if vf:expected[...,1]*=-1
            if tr:expected=expected[...,::-1].copy()
            assert np.array_equal(changed[f'{scale}_grid'].numpy(),expected)
    audit=read(BASE/'audits/preprocessing.json');verified={}
    for i,s in enumerate(new.samples):
        d=base.CACHE/'states'/s['capture_scene'];meta=d/'complete.json'
        assert sha(meta)==audit['states_sha256'][s['capture_scene']]
        records=read(meta)['arrays']
        for name in (s['id']+'.npy','target.npy'):
            r=records[name]
            if r['path'] not in verified:
                assert sha(r['path'])==r['sha256'];verified[r['path']]=r['sha256']
        if i%32==0:print('CACHE_CHECK',i,len(new.samples),flush=True)
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,prior=cohort(layer);samples=read(mf)['samples']
        rows=[json.loads(l) for l in (prior/'samples.jsonl').read_text().splitlines()]
        assert {r['sample'] for r in rows}=={s['id'] for s in samples}
        assert all(s['reuse']=='off' for s in samples)
        for name in ('noisy','official-weight','mono-ft-off','pa-off','c-off'):
            group=[r for r in rows if r['model']==name]
            assert len(group)==len(samples)
            for r in group:assert all(math.isfinite(v[k]) for v in r['metrics'] for k in ('hdr_rmse','psnr','ssim'))
    write(OUT/'audits/data-check.json',dict(complete=True,input_target_same_as_pa=True,augmentation_cases=tested,
         geometry_transform_cases=8,cache_files=verified,train_pairs=192,test_pairs=104,all_test_ids_match_prior=True))
if __name__=='__main__':main()
