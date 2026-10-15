from adapter import *
import subprocess

def main():
    check_source(True)
    assert not (OUT/'plan.json').exists()
    train_off=read(BASE/'config/train-off.json');train_on=read(BASE/'config/train-on.json')
    assert len(train_off['samples'])==len(train_on['samples'])==192
    assert {s['scene'] for s in train_off['samples']}==set(FAMILIES)
    pre=read(BASE/'audits/preprocessing.json')
    for state,digest in pre['states_sha256'].items():assert sha(CACHE/'states'/state/'complete.json')==digest
    jobs=[]
    for kind in ('pa-v','pa-w','pa-vw'):
        for mode in ('off','on'):
            cfg=read(BASE/'parallel-20260922/config/pa-on.json');name=kind+'-'+mode
            cfg.update(name=name,kind=kind,reuse=mode,model_id=f'centered-trunk-h4-h2-{kind}-splat',
                output=str(OUT/'results'/name),gpu_uuid=None,execution='one GPU/model, two workers, six independent jobs',
                resume_training_checkpoint=None,variant_source=str(OUT/'code/pa_variants.py'),
                private_fallback=kind in ('pa-v','pa-vw'),soft_splat=kind in ('pa-w','pa-vw'),
                soft_relative_window=.05,soft_depth_temperature=.01,source_importance_bound=2.)
            write(OUT/'config'/f'{name}.json',cfg);jobs.append(name)
    repo='/data2/syq/code/tauray-stereo-oidn-rig-replay-data'
    # Provenance snapshot only; do not edit or reset the dirty working tree.
    write(OUT/'audits/repository-before.json',dict(repo=repo,
        head=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip(),
        status=subprocess.check_output(['git','-C',repo,'status','--porcelain=v1'],text=True),
        diff=subprocess.check_output(['git','-C',repo,'diff','--binary'],text=True),
        cached_diff=subprocess.check_output(['git','-C',repo,'diff','--cached','--binary'],text=True)))
    write(OUT/'plan.json',dict(jobs=jobs,created_utc=subprocess.check_output(['date','-u','--iso-8601=seconds'],text=True).strip(),
        gpu_uuids=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625'],
        base=str(BASE),weights=record(WEIGHT),data=record(SOURCE),
        train_manifests={m:record(BASE/'config'/f'train-{m}.json') for m in ('off','on')},
        epochs=2000,global_pair_batch=8,micro_pair_batch=1,accumulation=8,
        checkpoint_policy='weights every epoch; latest full state every epoch; archival full state every 10 epochs; per-attempt output isolation',
        evaluation='after ALL SIX reach epoch2000: kitchen and three small train-scene cohorts, identical prior metrics',
        V='private self-eye full-depth preactivation fallback, shared backbone weights; no fabricated geometry or relaxed cross-eye masks; extra compute',
        W='source-space learned logits; FP32 soft splat inside 5% nearest-depth window, temperature1%; same source masks',
        training_unchanged=['official Adam, epoch OneCycle','official PU and l1_msssim','full-frame paired augmentation','official initialization','no validation/no test selection/no freezing'],
        scheduling='cron every10min; flock prevents duplicate controller; per-model locks; no test until all complete; GPU-loss resume own full-state only'))
    print('SETUP PASS',jobs)

if __name__=='__main__':main()
