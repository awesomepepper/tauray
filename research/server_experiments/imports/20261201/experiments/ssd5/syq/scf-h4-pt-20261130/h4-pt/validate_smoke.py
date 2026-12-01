from common import *
def main():
    source_audit();d=RUN/'dual-smoke'
    final=torch.load(d/'latest.training.pth',map_location='cpu',weights_only=True)
    assert final['smoke'] and final['epoch']==4 and final['step']==24
    assert final['successful_updates']==24 and final['amp_skips']==0
    assert final['scheduler']['last_epoch']==1
    assert final['initial_sha256']==state_hash(Pair()) and final['model_sha256']!=final['initial_sha256']
    assert len(final['ranks'])==2 and len({r['model_sha256'] for r in final['ranks']})==1
    assert all(r['updates']==[24] for r in final['ranks'])
    assert sha(final['checkpoint']['path'])==final['checkpoint']['sha256']
    resumes=[read(p) for p in (d/'attempts').glob('*/resume.json')]
    assert len(resumes)==1 and resumes[0]['epoch']==1
    assert all(r['optimizer_scheduler_scaler_exact'] and r['existing_rank_rng_exact'] and r['old_world_size']==r['new_world_size']==2 for r in resumes)
    gradients=list((d/'attempts').glob('*/gradients-rank*-epoch-*.json'));assert len(gradients)==8
    for p in gradients:
        rows=read(p);assert len(rows)==6
        for row in rows:
            for name in CONFIG['required_gradient_parameters']:
                assert row[name]['updated'] and row[name]['grad_nonzero']>0 and math.isfinite(row[name]['grad_norm'])
    for name in ('pt-data','pt-loader','model-tests','protocol'):assert read(RUN/f'audits/{name}.json')['complete']
    assert not (RUN/'results/latest.training.pth').exists(),'Formal starts fresh, never promotes smoke'
    proof=dict(complete=True,checkpoint=record(d/'latest.training.pth'),resume=resumes,world_sizes=[2],ranks_equal=True,amp_skips=0,steps=24,scheduler_ticks=1,full_frame=True,train_only=True,fresh_formal_initialization=True,unix=time.time())
    write(RUN/'audits/dual-validation.json',proof)
    write(RUN/'audits/approved.json',dict(complete=True,world_sizes=[2],validation=record(RUN/'audits/dual-validation.json'),source=record(RUN/'audits/sources.json'),unix=time.time()))
    print('REAL DATA TWO-GPU SMOKE AND RESUME PASSED',flush=True)
if __name__=='__main__':main()
