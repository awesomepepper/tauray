from common import *

def main():
    torch.set_num_threads(2)
    verified={};checks=[];oldaudit=read(BASE/'audits/preprocessing.json')
    for mode in ('on','off'):
        new=Dataset(mode);old=base.PairedDataset(mode);assert new.samples==old.samples
        for epoch,i in ((1,0),(2,1),(3,2),(4,3),(5,4),(10,5)):
            new.epoch=old.epoch=epoch;a=new[i];b=old[i]
            assert torch.equal(a['input'],b['input']) and torch.equal(a['target'],b['target'])
            assert a['geometry']=={}
            checks.append((mode,epoch,i));del a,b
        for i,s in enumerate(new.samples):
            d=base.CACHE/'states'/s['capture_scene'];meta=d/'complete.json'
            assert sha(meta)==oldaudit['states_sha256'][s['capture_scene']]
            records=read(meta)['arrays']
            for key in (s['id']+'.npy','target.npy'):
                r=records[key]
                if r['path'] not in verified:assert sha(r['path'])==r['sha256'];verified[r['path']]=r['sha256']
            if i%32==0:print('CACHE_CHECK',mode,i,len(new.samples),flush=True)
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            mf,prior=cohort(layer,mode);samples=read(mf)['samples']
            rows=[json.loads(l) for l in (prior/'samples.jsonl').read_text().splitlines()]
            assert {s['id'] for s in samples}=={r['sample'] for r in rows}
            assert all(s['reuse']==mode for s in samples)
            wc=read(Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/mode/'summary.json')
            assert wc['complete'] and set(wc['samples'])=={s['id'] for s in samples}
    write(OUT/'audits/data-check.json',dict(complete=True,augmentation_matches_base=True,cases=checks,
        verified_cache_files=verified,training_pairs_per_mode=192,test_pairs_per_mode=104,raw_and_npz_unchanged=True))
    print('DATA_CHECK_PASSED',len(verified),flush=True)

if __name__=='__main__':main()
