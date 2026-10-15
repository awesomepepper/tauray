from common import *
import subprocess,inspect
def main():
    check_base_source()
    for name in ('model-check','data-check','geometry-prepared'):
        assert read(OUT/'audits'/f'{name}.json')['complete']
    assert read(OUT/'performance-smoke/on/summary.json')['complete']
    smoke={}
    for mode in ('on','off'):
        name='wc-'+mode;status=read(OUT/'smoke'/name/'status.json')
        assert status['stage']=='complete' and status['epoch']>=2 and status['amp_skips']==0
        full=OUT/'smoke'/name/'latest.training.pth';s=torch.load(full,map_location='cpu',weights_only=True)
        assert s['smoke'] is True and s['epoch']==status['epoch'] and min(status['optimizer_updates'])>0
        assert all(k in s for k in ('optimizer','scheduler','scaler','cpu_rng','cuda_rng'))
        assert sha(s['checkpoint']['path'])==s['checkpoint']['sha256']
        assert status['source_weight_norm']>0 and status['skip_source_weight_norm']>0
        assert read(OUT/'eval-smoke/smoke'/mode/'summary.json')['complete']
        smoke[name]=dict(status=status,full=record(full))
    resumes=list((OUT/'smoke/wc-on/attempts').glob('*/resume.json'))
    assert resumes and any(read(p)['epoch']==2 and read(p)['optimizer_scheduler_scaler_exact'] and read(p)['rng_exact'] for p in resumes)
    for mode in ('on','off'):
        dest=OUT/'results'/('wc-'+mode)
        assert not dest.exists(),f'Existing formal output must be inspected: {dest}'
    model=OUT/'code/warp_concat.py'
    repository=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn/stereo_oidn/warp_concat.py')
    assert sha(model)==sha(repository)
    paths=list(OUT.glob('*.py'))+list((OUT/'code').glob('*.py'))+list((OUT/'config').glob('*.json'))
    paths += [OUT/'PROTOCOL.txt',OUT/'performance-smoke/on/summary.json',OUT/'geometry-index.json',BASE/'core.py',BASE/'train.py',BASE/'evaluation-20260923/evaluate.py']
    paths += list((BASE/'upstream/training').glob('*.py'))
    paths += [OUT/'audits'/f'{n}.json' for n in ('model-check','data-check','geometry-prepared')]
    files={str(p):sha(p) for p in paths}
    write(OUT/'audits/approved.json',dict(complete=True,unix=time.time(),files=files,smoke=smoke,
        resume_exact=True,python=sys.executable,torch=torch.__version__,source_record=record(repository),
        git_head=read(OUT/'audits/bootstrap.json')['git_head'],frozen_model=record(model),
        normal_space='world-space mapped normals, renderer model-normal transform; no eye rotation needed',
        geometry='direct depth/camera reprojection, all nonzero bilinear taps depth-tested',
        formal_starts_from_official=True,smoke_never_used_to_initialize_formal=True))
    print('APPROVED',len(files),flush=True)
if __name__=='__main__':main()
