from high_common import *
def main():
    torch.set_num_threads(4);source_audit()
    s=read(ROOT/'results/high-ft-on/status.json');assert s['epoch']>=1 and s['world_size']==2 and s['global_pair_batch']==8
    assert s['amp_skips']==0 and s['optimizer_updates'][0]>=24 and s['checkpoint_writer_rank']==0
    assert sha(s['checkpoint'])==s['checkpoint_sha256']
    state=torch.load(s['checkpoint'],map_location='cpu',weights_only=True)
    net=Pair();initial=state_hash(net);assert initial==state['initial_sha256']
    net.load_state_dict(state['model_state'],strict=True);assert state_hash(net)==s['model_sha256']!=initial
    full=torch.load(ROOT/'results/high-ft-on/latest.training.pth',map_location='cpu',weights_only=True)
    assert full['epoch']>=s['epoch'] and all(k in full for k in ('optimizer','scheduler','scaler','ranks','checkpoint'))
    assert sha(full['checkpoint']['path'])==full['checkpoint']['sha256']
    for r in s['ranks']:
        assert r['model_sha256']==s['model_sha256']
        assert str(ROOT/'train.py').encode() in Path(f"/proc/{r['pid']}/cmdline").read_bytes()
    for name,b in read(ROOT/'pa-resume-backups.json').items():
        assert sha(b['backup']['path'])==b['backup']['sha256']==sha(b['original']['path'])
    write(ROOT/'launch-audit.json',dict(complete=True,formal=s,official_initialization=net.initialization,
        full_state_epoch=full['epoch'],source_hashes_verified=True,pa_backups_verified=True,
        approved=str(ROOT/'approved.json'),launch=str(ROOT/'launch.json'),unix=time.time()))
    print('VERIFIED: formal epoch',s['epoch'],'two GPUs, matching model hashes, optimizer updates',s['optimizer_updates'],'full state epoch',full['epoch'])
if __name__=='__main__':main()
