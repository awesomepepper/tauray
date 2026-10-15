from common import *
import ast

def main():
    assert not (OUT/'audits/approved.json').exists()
    check_base_source()
    for f in list(OUT.glob('*.py'))+list((OUT/'code').glob('*.py')):ast.parse(f.read_text(),filename=str(f))
    for name in ('model-check','data-check','controller-check','scf-pause'):
        assert read(OUT/'audits'/f'{name}.json')['complete'],name
    assert read(OUT/'audits/model-check.json')['skipped']==0
    assert read(OUT/'performance-smoke/on/summary.json')['complete']
    parent=read(OUT/'audits/bootstrap.json')
    for f,h in parent['parent_files'].items():assert sha(f)==h,f
    for mode in ('on','off'):
        cfg=read(OUT/'config'/f'dc6-{mode}.json');old=read(Path(parent['parent'])/'config'/f'wc-{mode}.json')
        for k in ('epochs','global_pair_batch','micro_pair_batch','gradient_accumulation','world_size','height','width','full_frame','learning_rate_max','lr_warmup','optimizer','weight_decay','loss','msssim_weights','freeze','exposure','seed','compile','validation','test_selection'):
            assert cfg[k]==old[k],k
        assert cfg['model_id']==MODEL_ID and cfg['input_channels']==18 and cfg['output_channels']==6 and cfg['reuse']==mode
        result=OUT/'smoke'/('dc6-'+mode);s=read(result/'status.json')
        assert s['stage']=='complete' and s['epoch']==4 and s['amp_skips']==0 and s['output_head_max_difference']>0
        full=torch.load(result/'latest.training.pth',map_location='cpu',weights_only=True)
        assert full['smoke'] and full['epoch']==4 and full['config']==cfg
        assert sha(full['checkpoint']['path'])==full['checkpoint']['sha256']==s['checkpoint_sha256']
        resumes=list((result/'attempts').glob('*/resume.json'));assert len(resumes)==1
        r=read(resumes[0]);assert r['epoch']==2 and r['optimizer_scheduler_scaler_exact'] and r['rng_exact']
        assert read(OUT/'eval-smoke/smoke'/mode/'summary.json')['complete']
        for f in (result/'attempts').glob('*/initialization.json'):
            i=read(f);assert i['source']['path']==str(OUT/'code/direct_concat.py') and i['official']['official']['exact_load']
        assert not (OUT/'results'/('dc6-'+mode)).exists(),'Existing formal output must be inspected'
    paths=list(OUT.glob('*.py'))+list((OUT/'code').glob('*.py'))+list((OUT/'config').glob('*.json'))
    paths+=[OUT/'PROTOCOL.txt',BASE/'core.py',BASE/'train.py',BASE/'evaluation-20260923/evaluate.py',base.WEIGHT,BASE/'audits/preprocessing.json']
    paths+=list((BASE/'upstream/training').glob('*.py'))+list((BASE/'code').rglob('*.py'))
    for mode in ('on','off'):
        paths.append(BASE/'config'/f'train-{mode}.json')
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            mf,prior=cohort(layer,mode);paths += [mf,prior/'summary.json',prior/'samples.jsonl']
            paths.append(Path(parent['parent'])/'evaluation'/layer/mode/'summary.json')
    paths += [OUT/'audits'/f'{x}.json' for x in ('model-check','data-check','controller-check','scf-pause','bootstrap')]
    # Freeze dependency source and completed baseline summaries used by later benchmarks/reports.
    scf=Path('/data2/syq/stereo-oidn-scf-20261008');wc=Path(parent['parent'])
    paths += [wc/'code/warp_concat.py',wc/'geometry-index.json',scf/'geometry-index.json']+list((scf/'code').rglob('*.py'))
    for layer in ('kitchen','oldnoise','newnoise','newpose'):paths.append(scf/'evaluation/epoch-2000'/layer/'summary.json')
    write(OUT/'audits/approved.json',dict(complete=True,files={str(p):sha(p) for p in paths},unix=time.time(),
        model_id=MODEL_ID,initialization='input halves; original middle; duplicated untied outputs',fresh_official=True,
        full_frame=True,smoke_never_used_to_initialize_formal=True,exact_resume_both_modes=True,
        git_head=parent['git_head'],repository_untouched=True,python=sys.executable,torch=torch.__version__))
    print('APPROVED',len(paths),flush=True)
if __name__=='__main__':main()
