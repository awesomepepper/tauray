from common import *

probe=RUN/'triple-smoke'
st=torch.load(probe/'latest.training.pth',map_location='cpu',weights_only=True)
assert st['epoch']==2 and st['smoke'] and st['step']==st['successful_updates']==12 and not st['amp_skips']
assert st['config']['world_size']==3 and st['config']['global_pair_batch']==8
assert len(st['ranks'])==3 and {r['model_sha256'] for r in st['ranks']}=={st['model_sha256']}
assert all(r['updates']==[12] for r in st['ranks'])
a=Path(st['checkpoint']['path']).parents[1];resume=read(a/'resume.json')
assert resume['old_world_size']==2 and resume['new_world_size']==3 and resume['epoch']==1
assert resume['optimizer_scheduler_scaler_exact'] and resume['existing_rank_rng_exact']
for rank in range(3):
    assert len(read(a/f'gradients-rank{rank}-epoch-0002.json'))==6
write(RUN/'audits/triple-validation.json',dict(complete=True,world_sizes=[3],resume=resume,
     pairs_per_epoch=48,steps_tested=6,global_pair_batch=8,rank_digests_equal=True,
     probe_checkpoint=record(probe/'latest.training.pth'),sources=record(RUN/'audits/triple-sources.json')))
