"""Validate isolated actual-state migration or dual smoke before allowing DDP."""
from common import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['actual','smoke'],required=True);args=ap.parse_args()
    source_audit();d=RUN/('migration-probe' if args.kind=='actual' else 'dual-smoke')
    origin=torch.load(d/'origin.training.pth',map_location='cpu',weights_only=True)
    final=torch.load(d/'latest.training.pth',map_location='cpu',weights_only=True)
    assert origin['config']['world_size']==1 and final['config']['world_size']==2
    epochs=1 if args.kind=='actual' else 2;steps=24 if args.kind=='actual' else 2
    assert final['epoch']==origin['epoch']+epochs and final['step']==origin['step']+steps
    assert final['scheduler']['last_epoch']==origin['scheduler']['last_epoch']+epochs
    assert final['initial_sha256']==origin['initial_sha256'] and final['smoke']==(args.kind=='smoke')
    assert len(final['ranks'])==2 and len({r['model_sha256'] for r in final['ranks']})==1
    assert all(r['updates']==[final['successful_updates']] for r in final['ranks'])
    assert final['successful_updates']>origin['successful_updates']
    assert final['successful_updates']-origin['successful_updates']+final['amp_skips']-origin['amp_skips']==steps
    assert sha(final['checkpoint']['path'])==final['checkpoint']['sha256']
    resumes=[read(p) for p in (d/'attempts').glob('*/resume.json')];assert len(resumes)==epochs
    assert any(r['old_world_size']==1 and r['new_world_size']==2 for r in resumes)
    assert all(r['optimizer_scheduler_scaler_exact'] and r['existing_rank_rng_exact'] for r in resumes)
    if args.kind=='smoke':
        assert final['amp_skips']==origin['amp_skips']==0
        gradients=list((d/'attempts').glob('*/gradients-rank*-epoch-*.json'));assert len(gradients)==4
        for p in gradients:
            for row in read(p):
                for n in CONFIG['required_gradient_parameters']:assert row[n]['updated'] and row[n]['grad_nonzero']>0
    else:
        assert sha(RUN/'results/latest.training.pth')==sha(d/'origin.training.pth'),'Probe must never advance formal state'
    proof=dict(complete=True,kind=args.kind,origin=record(d/'origin.training.pth'),validated=record(d/'latest.training.pth'),
               ranks_equal=True,resume=resumes,formal_probe_not_promoted=True,unix=time.time())
    write(RUN/'audits/dual-validation.json',proof)
    gate=read(RUN/'audits/approved.json');gate['world_sizes']=[1,2];gate['dual_validation']=record(RUN/'audits/dual-validation.json')
    write(RUN/'audits/approved.json',gate);print('DUAL GPU VALIDATION PASSED',RUN.name,flush=True)


if __name__=='__main__':main()
