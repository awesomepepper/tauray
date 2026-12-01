from common import *
def main():
    source_audit();d=RUN/'smoke'
    final=torch.load(d/'latest.training.pth',map_location='cpu',weights_only=True)
    assert final['smoke'] and final['epoch']==4 and final['step']==24
    assert final['successful_updates']==24 and final['amp_skips']==0 and final['scheduler']['last_epoch']==1
    assert final['config']['world_size']==1 and final['config']['gradient_accumulation']==8
    net=Pair();assert not hasattr(net.network,'local_fusion')
    assert final['initial_sha256']==state_hash(net) and final['model_sha256']!=final['initial_sha256']
    net.load_state_dict(final['model_state'],strict=True);assert state_hash(net)==final['model_sha256']
    assert len(final['ranks'])==1 and final['ranks'][0]['updates']==[24]
    assert sha(final['checkpoint']['path'])==final['checkpoint']['sha256']
    resumes=[read(p) for p in (d/'attempts').glob('*/resume.json')]
    assert len(resumes)==1 and resumes[0]['epoch']==1
    assert all(r['optimizer_scheduler_scaler_exact'] and r['existing_rank_rng_exact'] and r['old_world_size']==r['new_world_size']==1 for r in resumes)
    gradients=list((d/'attempts').glob('*/gradients-rank*-epoch-*.json'));assert len(gradients)==4
    all_rows=[]
    for p in gradients:
        rows=read(p);assert len(rows)==6;all_rows.extend(rows)
        for row in rows:
            for name in CONFIG['required_gradient_parameters']:
                assert row[name]['updated'] and row[name]['grad_nonzero']>0 and math.isfinite(row[name]['grad_norm'])
    for prefix in ('network.center_fusion.','network.source_importance.'):
        assert any(name.startswith(prefix) and v['updated'] and v['grad_nonzero']>0 for row in all_rows for name,v in row.items()),prefix
    for name in ('pt-data','pt-loader','model-tests','protocol'):assert read(RUN/f'audits/{name}.json')['complete']
    assert not (RUN/'results/latest.training.pth').exists(),'Never promote smoke weights'
    proof=dict(complete=True,checkpoint=record(d/'latest.training.pth'),resume=resumes,world_sizes=[1],
        amp_skips=0,steps=24,scheduler_ticks=1,full_frame=True,train_only=True,all_parameter_groups_learn=True,
        no_ls_d_module=True,fresh_formal_initialization=True,unix=time.time())
    write(RUN/'audits/single-validation.json',proof)
    write(RUN/'audits/approved.json',dict(complete=True,world_sizes=[1],validation=record(RUN/'audits/single-validation.json'),source=record(RUN/'audits/sources.json'),unix=time.time()))
    print('REAL DATA SINGLE-GPU SMOKE AND RESUME PASSED',flush=True)
if __name__=='__main__':main()
