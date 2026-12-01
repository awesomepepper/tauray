"""Reuse authenticated immutable PT data; rehash every changed file."""
from common import *
from concurrent.futures import ThreadPoolExecutor
PREVIOUS=Path('/ssd3/syq/scf-h16-lsd-pt-20261126/h16-lsd-pt')

def main():
    frozen=read(PREVIOUS/'audits/sources.json')['files']
    proof=PREVIOUS/'audits/pt-data.json'
    assert sha(proof)==frozen[str(proof)]
    for name in ('pt-bindings.json','geometry-index.json','pt_data.py'):
        assert sha(RUN/name)==frozen[str(PREVIOUS/name)],name
    previous=read(proof);assert previous['complete'] and previous['cohort_sizes']=={'train':960,'test':160}
    verified={};rehashed=[]
    def check(item):
        path,rec=item;p=Path(path);st=p.stat();assert st.st_size==rec['bytes'],path
        changed=st.st_mtime_ns!=rec['mtime_ns']
        if changed:
            assert sha(p)==rec['sha256'],path
            if p.suffix=='.npy':assert np.isfinite(np.load(p,mmap_mode='r')).all(),path
        return path,dict(rec,mtime_ns=st.st_mtime_ns),changed
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path,rec,changed in pool.map(check,previous['files'].items()):
            verified[path]=rec
            if changed:rehashed.append(path)
    assert all(sha(p)==h for p,h in previous['original_metadata'].items())
    report=dict(previous,files=verified,prior_full_sha256_audit=record(proof),
        unchanged_files_reused=len(verified)-len(rehashed),changed_files_rehashed=rehashed,unix=time.time())
    write(RUN/'audits/pt-data.json',report)
    # The new experiment differs only in architecture and single-GPU execution.
    prior=read(PREVIOUS/'config.json')
    keys=('epochs','final_epoch','seed','train_pairs','global_pair_batch','global_eye_batch',
          'micro_pair_batch','updates_per_epoch','planned_updates','scheduler_points','scheduler_interval_updates',
          'learning_rate_max','lr_warmup','weight_decay','gradient_clip','msssim_weights','full_frame','height','width',
          'precision','freeze','validation','test_selection','compile','scaler_init','pt_data_root','geometry_cache')
    assert all(CONFIG[k]==prior[k] for k in keys)
    assert CONFIG['model_id']=='centered-trunk-h16-h16-scf-splat' and CONFIG['local_fusion'] is None
    assert CONFIG['world_size']==1 and CONFIG['gradient_accumulation']==CONFIG['per_rank_pair_batch']==8
    assert CONFIG['planned_updates']==400*120==CONFIG['scheduler_points']*CONFIG['scheduler_interval_updates']
    assert sha(parent.WEIGHT)==CONFIG['official_weight_sha256']
    write(RUN/'audits/protocol.json',dict(complete=True,shared_pt_protocol_keys=list(keys),epochs=400,
        global_pair_batch=8,world_size=1,accumulation=8,planned_updates=48000,scheduler_ticks=2000,
        local_fusion=None,initialization='fresh official OIDN TZA only; no trained checkpoint',raw_required_for_training=False))
    print('PT DATA AND PROTOCOL VERIFIED',len(verified),'files;',len(rehashed),'rehashed',flush=True)
if __name__=='__main__':main()
