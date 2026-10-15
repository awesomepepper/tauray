from common import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
def main():
    pt.verify_sources()
    plan=read(PT/'plan.json');index=read(WC/'geometry-index.json')['samples']
    oldcfg=read(PT/'config/pa-pt.json')
    uuids=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
    for i,kind in enumerate(KINDS):
        cfg=dict(oldcfg,name=kind+'-pt',kind=kind,model_id=KINDS[kind].model_id,gpu_uuid=uuids[i])
        cfg.update(output=str(OUT/'results'/cfg['name']),data_config=str(PT/'config/train.json'))
        dest=OUT/'config'/f'{kind}-pt.json'
        if dest.exists():assert read(dest)==cfg
        else:write(dest,cfg)
    mapping={};records={};markers={}
    def add(r):
        assert r['path'] not in records or records[r['path']]==r['sha256']
        records[r['path']]=r['sha256']
    def marker(p):markers[str(p)]=sha(p)
    for state in plan['states']:
        name=state['name'];entry=index[state['source']['id']];add(entry['ready']);add(entry['capture'])
        ready=read(entry['ready']['path'])
        for file,h in ready['files'].items():add(dict(path=str(Path(entry['ready']['path']).parent/file),sha256=h))
        d=pt.DATA/'cache'/name
        meta=read(d/'state.json');done=read(d/'complete.json')
        assert done['complete'] and meta['source']==state['source'] and done['samples']==state['samples']
        marker(d/'state.json');marker(d/'complete.json')
        for r in meta['records']:
            if r['path'] in (meta['target_cache'],meta['aux_cache']):add(r)
        # Preprocessing records contain authenticated PT color arrays.
        assert {r['path'] for r in done['colors']}=={s['color_cache'] for s in state['samples']}
        for r in done['colors']:add(r)
        mapping[name]=entry
    write(OUT/'geometry-index.json',dict(states=mapping,source=record(WC/'geometry-index.json')))
    print('HASH_CHECK_FILES',len(records),flush=True)
    def check(kv):
        p,h=kv;assert sha(p)==h,p
    with ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(check,records.items()))
    for f in [PT/'plan.json',PT/'config/train.json',PT/'config/test.json',PT/'pt_common.py',PT/'source-snapshot.json',
              WC/'geometry-index.json',WC/'code/warp_concat.py',DC/'code/direct_concat.py']:marker(f)
    train=read(PT/'config/train.json')['samples'];test=read(PT/'config/test.json')['samples']
    assert len(train)==960 and len(test)==160 and {s['scene'] for s in test}=={'kitchen'}
    assert {s['scene'] for s in train}==set(pt.FAMILIES)
    counts=Counter((s['scene'],s['spp']) for s in train);assert set(counts.values())=={32}
    # Exact old PT input/target parity, preserving global sample index and augmentation RNG.
    reference=pt.PTDataset();ours=Dataset('wc')
    parity=[]
    for epoch,i in [(1,0),(2,9),(3,800),(4,809)]:
        reference.epoch=ours.epoch=epoch;a=reference[i];b=ours[i]
        assert a['id']==b['id'] and torch.equal(a['input'],b['input']) and torch.equal(a['target'],b['target'])
        assert b['input'].shape[0:2]==(2,9)
        assert b['geometry']['mask'].shape[-2:]==b['input'].shape[-2:]
        parity.append(dict(epoch=epoch,index=i,shape=list(b['input'].shape)))
        del a,b
    write(OUT/'audits/data.json',dict(complete=True,authenticated_files=len(records),data_records=records,
        marker_files=markers,parity=parity,train_pairs=960,test_pairs=160,scene_spp_counts={str(k):v for k,v in counts.items()},
        existing_pt_only=True,old_reSTIR_RGB_excluded=True,reference_aux_reused=True))
    write(OUT/'provenance.json',dict(source_config=record(PT/'config/pa-pt.json'),source_plan=record(PT/'plan.json'),
        wc=record(WC/'code/warp_concat.py'),dc6=record(DC/'code/direct_concat.py'),official=record(base.WEIGHT),
        python=sys.executable,torch=torch.__version__,protocol='400 epochs x120 planned updates =48000; one model per GPU; no resume from old models',
        note='Epoch/update budget matches this study, not a claim about unpublished official original training data size.'))
    print('DATA_CHECK_PASSED',flush=True)
if __name__=='__main__':main()
