"""Read-only authentication; write independent relocated bindings, never source manifests."""
from common import *
from concurrent.futures import ThreadPoolExecutor

DATA=Path(CONFIG['pt_data_root']); META=DATA/'source-metadata'
def relocate(p):
    old='/data1/syq/stereo-oidn-pt-input-20260924'
    if str(p).startswith(old+'/'):return DATA/str(p)[len(old)+1:]
    assert str(p).startswith(('/data1/','/data2/','/data3/')),p
    return DEPLOY/str(p).lstrip('/')

def main():
    original={str(p):sha(p) for p in META.rglob('*') if p.is_file()}
    manifest=read(META/'dataset_manifest.json');plan=read(META/'plan.json')
    assert manifest['complete'] and manifest['old_noisy_used'] is False
    cohorts={k:read(META/f'config/{k}.json')['samples'] for k in ('train','test')}
    assert len(cohorts['train'])==960 and len(cohorts['test'])==160
    assert all(cohorts[k]==manifest[k] for k in cohorts)
    old_index=read('/ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-sequence-20261112/h1-off/geometry-index.json')['samples']
    old_samples={s['id']:s for split in cohorts for s in read(parent.BASE/f'config/{split}-off.json')['samples']}
    expected={}; roles={}; bindings={}; geom={}; states={}; all_ids=set();rng=set();captures={}
    def add(rec,role='metadata',local=None):
        p=str(local or relocate(rec['path']));entry={'sha256':rec['sha256'],'bytes':rec.get('bytes')}
        if p in expected:assert expected[p]==entry,p
        expected[p]=entry;roles.setdefault(p,set()).add(role);return p
    completes={Path(r['path']).parent.name:r for r in manifest['states']}
    assert len(completes)==112
    for ps in plan['states']:
        name=ps['name'];split=ps['split'];cp=add(completes[name]);done=read(cp)
        assert done['complete'] and done['state']==name and done['split']==split
        samples=[s for s in cohorts[split] if s['state']==name]
        assert samples==ps['samples']==done['samples'] and len(samples)==10
        assert {(s['spp'],s['slot']) for s in samples}=={(s,t) for s in (1,2,4,8,16) for t in (0,1)}
        mp=add(done['static']);meta=read(mp);assert meta['state']==name and meta['split']==split
        assert meta['source']==ps['source'] and meta['old_noisy_used'] is False
        source=meta['source'];old=old_samples[source['id']]
        for key in ('camera_sequence_id','camera_sequence_index','capture_scene','source_frame','pose_id','scene','split','rig_profile_id'):
            assert source[key]==old[key],(name,key)
        for key in ('sample_archive','static_archive','geometry_archive'):
            assert source[key]['sha256']==old[key]['sha256'],(name,key)
            add(source[key],key)
        assert math.isclose(meta['exposure'],math.sqrt(math.prod(meta['eye_exposures'])),rel_tol=1e-14)
        assert done['reference']['passed']
        selected={meta['target_cache']:'target',meta['aux_cache']:'aux'}
        for rec in meta['records']:
            add(rec,selected.get(rec['path'],'legacy_geometry_not_consumed'))
        assert set(selected)<=set(r['path'] for r in meta['records'])
        entry=old_index[source['id']];assert entry['source_frame']==source['source_frame']==16
        rp=add(entry['ready'],local=entry['ready']['path']);info=read(rp)
        capture_path=Path(entry['capture']['path'])
        if str(capture_path) not in captures:
            original_capture=ROOT/'repo/research/migrations/selected_training_live_20261111/sources'/capture_path.relative_to(DEPLOY)
            add(entry['capture'],local=original_capture)
            def relocated_tree(v):
                if isinstance(v,str):return str(DEPLOY)+v if v.startswith(('/data1/','/data2/','/data3/')) else v
                if isinstance(v,list):return [relocated_tree(x) for x in v]
                if isinstance(v,dict):return {k:relocated_tree(x) for k,x in v.items()}
                return v
            capture=read(capture_path)
            assert relocated_tree(read(original_capture))==capture
            add(record(capture_path),local=capture_path)
            captures[str(capture_path)]=capture
        candidates=[s for s in captures[str(capture_path)]['samples'] if s['scene']==name and s['camera_sequence_index']==16 and s['seed']==source['seed'] and s['reuse']==source['reuse']]
        assert len(candidates)==1 and candidates[0]['cameras']==info['identity']['cameras'],name
        assert info['identity']['geometry']==source['geometry_archive']['sha256']
        assert info['identity']['scales']==[1] and set(info['files'])=={f'{scale}_{k}.npy' for scale in (1,) for k in ('grid','valid','center_depth','visibility')} and info['identity']['schema']=='scf-wide-canvas-v2'
        assert info['identity']['padding_yx']==[0,512] and info['size']==[1760,1680] and info['center_size']==[1760,2704]
        for filename,h in info['files'].items():
            if not filename.startswith('1_'):continue
            p=Path(rp).parent/filename;add({'sha256':h},'h1_geometry',local=p)
        records={r['path']:r for r in done['colors']};assert len(records)==10
        for s in samples:
            assert s['id'] not in all_ids;all_ids.add(s['id'])
            assert s['scene']==source['scene'] and s['pose']==source['pose_id'] and s['split']==split
            assert s['eye_rng_z']==[s['seed'],s['seed']+1] and not rng.intersection(s['eye_rng_z']);rng.update(s['eye_rng_z'])
            color=add(records[s['color_cache']],'color')
            bindings[s['id']]={**s,'color_cache':color,'target_cache':str(relocate(meta['target_cache'])),'aux_cache':str(relocate(meta['aux_cache'])),'exposure':meta['exposure'],'source_state_json':mp,'original_sample':s}
            geom[s['id']]=entry
        states[name]={'split':split,'exposure':meta['exposure'],'state_json':mp,'geometry_key':entry['key']}
    assert set(states)==set(completes)
    train_states={s['state'] for s in cohorts['train']};test_states={s['state'] for s in cohorts['test']}
    assert len(train_states)==96 and len(test_states)==16 and train_states.isdisjoint(test_states)
    assert set(s['scene'] for s in cohorts['test'])=={'kitchen'}
    assert 'kitchen' not in {s['scene'] for s in cohorts['train']}
    train_hashes={expected[bindings[s['id']]['color_cache']]['sha256'] for s in cohorts['train']}
    test_hashes={expected[bindings[s['id']]['color_cache']]['sha256'] for s in cohorts['test']}
    assert train_hashes.isdisjoint(test_hashes)
    prior_path=Path('/ssd5/syq/scf-h4-pt-20261130/h4-pt/audits/pt-data.json')
    assert sha(prior_path)==read(prior_path.parent/'sources.json')['files'][str(prior_path)]
    prior=read(prior_path)['files']
    def check(item):
        path,rec=item;p=Path(path);assert p.is_file(),path
        st=p.stat();assert rec['bytes'] is None or st.st_size==rec['bytes'],path
        previous=prior.get(path)
        if previous and previous['sha256']==rec['sha256'] and previous['bytes']==st.st_size and previous['mtime_ns']==st.st_mtime_ns and set(previous['roles'])==roles[path]:
            return path,previous
        assert sha(p)==rec['sha256'],('HASH',path)
        info={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':rec['sha256'],'roles':sorted(roles[path])}
        if p.suffix=='.npy':
            a=np.load(p,mmap_mode='r');assert np.isfinite(a).all(),path
            info.update(shape=list(a.shape),dtype=str(a.dtype))
            if roles[path]&{'color','target','aux'}:
                assert a.dtype==np.float16 and a.shape[0]==2 and a.shape[-2:]==(1760,1680),path
                assert a.shape[1] in ((6,9) if 'aux' in roles[path] else (3,)),path
                used=a[:,3:9] if 'aux' in roles[path] and a.shape[1]==9 else a
                assert used.min()>=0 and used.max()<=1,path
            if 'h1_geometry' in roles[path]:assert a.dtype==np.float32
        return path,info
    verified={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(path,info) in enumerate(pool.map(check,expected.items()),1):
            verified[path]=info
            if i%100==0:print('VERIFIED',i,len(expected),flush=True)
    assert original=={str(p):sha(p) for p in META.rglob('*') if p.is_file()}
    write(RUN/'pt-bindings.json',{'complete':True,'train':[bindings[s['id']] for s in cohorts['train']],'test':[bindings[s['id']] for s in cohorts['test']],'states':states})
    write(RUN/'geometry-index.json',{'complete':True,'samples':geom,'geometry_mapping':'PT source camera/frame/archive identity -> authenticated native H1 geometry; legacy PT geometry unused'})
    write(RUN/'audits/pt-data.json',{'complete':True,'verified_files':len(verified),'files':verified,'original_metadata':original,'cohort_sizes':{k:len(v) for k,v in cohorts.items()},'train_test_disjoint':True,'raw_required_for_training':False,'source_manifests_unchanged':True,'geometry_scale':1,'unix':time.time()})
    print('PT DATA AUDIT PASSED',len(verified),flush=True)

if __name__=='__main__':main()
