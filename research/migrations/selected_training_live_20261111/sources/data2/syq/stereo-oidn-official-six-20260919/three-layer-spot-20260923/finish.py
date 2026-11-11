"""Fail-closed bounded capture acceptance, paired audits and automatic final evaluation."""
import sys,time,subprocess,traceback,statistics,csv
from pathlib import Path
from prepare import *

def accept():
    import numpy as np
    plan=read(ROOT/'plan.json');cohorts={layer:list(s) for layer,s in plan['existing_samples'].items()}
    for j in plan['jobs']:
        dest=ROOT/'dataset'/j['suite']/j['name'];assert read(dest/'verification.json')['complete']
        cohort=read(dest/'dataset_manifest.json')['samples'];assert len(cohort)==4
        # Individual preprocessing manifests use paths relative to their own
        # directory. Resolve on the in-memory derivative before combining;
        # leave all source manifests and NPZ archives unchanged.
        for sample in cohort:
            for key in ['static_archive','geometry_archive','sample_archive']:
                path=Path(sample[key]['path'])
                if not path.is_absolute():
                    path=(dest/path).resolve()
                    assert path.is_relative_to(dest.resolve()),path
                    sample[key]['path']=str(path)
                assert path.is_file(),path
        if j['suite']=='newpose':
            report=read(ROOT/'raw'/j['suite']/j['name']/'adaptive_reference_report.json')
            assert report['complete'] and all(s['passed'] for s in report['states'])
            for state in report['states']:
                streams=[t['seed'] for branch in state['reference_branches'] for t in branch['streams']]
                assert not set(streams).intersection(sum(SEEDS.values(),[])+plan['train_seeds'])
        cohorts[j['suite']]+=cohort
    training=read(TRAIN/'config/train-off.json')['samples']+read(TRAIN/'config/train-on.json')['samples']
    geo=['eye_to_center_splat','eye_to_center_splat_mask','center_to_eye_grid','center_to_eye_mask','depth','stereo_safe_mask','risk_mask']
    verified={};checks=[];state_checks=set()
    for layer,cohort in cohorts.items():
        assert len(cohort)==48
        for sample in cohort:
            for key in ['static_archive','geometry_archive','sample_archive']:
                r=sample[key]
                if r['path'] not in verified:assert sha(r['path'])==r['sha256'];verified[r['path']]=r
            assert sample['seed'] in SEEDS[layer] and sample['seed'] not in plan['train_seeds']
            if layer!='newnoise':continue
            old=next(s for s in training if s['scene']==sample['scene'] and s['pose_id']==sample['pose_id'] and s['reuse']==sample['reuse'] and s['seed']==330001)
            state=(sample['scene'],sample['pose_id'])
            if state not in state_checks:
                with np.load(old['static_archive']['path']) as a,np.load(sample['static_archive']['path']) as b:assert np.array_equal(a['target'],b['target']),state
                with np.load(old['geometry_archive']['path']) as a,np.load(sample['geometry_archive']['path']) as b:
                    assert all(np.array_equal(a[k],b[k]) for k in geo),state
                state_checks.add(state)
            with np.load(old['sample_archive']['path']) as a,np.load(sample['sample_archive']['path']) as b:
                assert np.array_equal(a['albedo'],b['albedo']) and np.array_equal(a['normal'],b['normal']),sample['id']
                assert not np.array_equal(a['color'],b['color']),sample['id']
            checks.append(sample['id'])
        for mode in ['off','on']:
            samples=sorted([s for s in cohort if s['reuse']==mode],key=lambda s:(s['scene'],s['pose_id'],s['seed']))
            assert len(samples)==24 and {s['scene'] for s in samples}==set(FAMILIES)
            assert all(sum(s['scene']==f for s in samples)==4 for f in FAMILIES)
            write(ROOT/'manifests'/f'{layer}-{mode}.json',dict(samples=samples,layer=layer,reuse=mode,plan=record(ROOT/'plan.json')))
    write(ROOT/'acceptance.json',dict(complete=True,identical_oldpose_target_geometry_aovs=True,oldpose_states=len(state_checks),
        changed_noisy_inputs=checks,verified=list(verified.values()),samples_per_layer=48))

def report():
    summaries={}
    for layer in ['oldnoise','newnoise','newpose']:
        summaries[layer]={}
        for mode in ['off','on']:
            path=TRAIN/'evaluation-train-spot-20260923'/mode if layer=='oldnoise' else ROOT/'evaluation'/layer/mode
            s=read(path/'summary.json');assert s['complete']
            assert all(r['pairs']==24 and r['eye_images']==48 for r in s['results'].values())
            summaries[layer][mode]=s
    write(ROOT/'summary.json',dict(complete=True,summaries=summaries,unix=time.time()))
    lines=['# 三层小规模训练场景抽查','',
        '六场景，每层每场景2姿态×2种子×reuse off/on；每层48对双目/96眼图，三层144对。固定第2000轮，不选模。',
        '旧姿态p00/p08；新姿态n00/n06为训练姿态之间的预先固定插值。旧噪声参与过训练，新噪声种子与训练互斥。',
        'HDR RMSE为逐眼原始线性辐射RMSE的平均；sRGB使用官方Hable、显示曝光1和官方PSNR/SSIM。推理曝光仅来自noisy，双眼共享。',
        '新旧噪声的reference、geometry、albedo、normal逐值相同；新姿态reference独立生成且收敛验收通过。',
        '官方权重为单目UNet双眼独立推理+共享曝光，不是原生RT API。此为已见场景抽查，不证明未见场景泛化。','']
    csvrows=[]
    titles={'oldnoise':'旧姿态＋旧噪声','newnoise':'旧姿态＋新噪声','newpose':'新姿态＋新噪声'}
    for layer in summaries:
        lines+=['## '+titles[layer],'','| reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---|---:|---:|---:|']
        for mode,s in summaries[layer].items():
            for name in ['noisy','official-weight','mono-ft-'+mode,'pa-'+mode,'c-'+mode]:
                v=s['results'][name];lines.append(f'| {mode} | {name} | {v["hdr_rmse"]:.6f} | {v["psnr"]:.4f} | {v["ssim"]:.6f} |')
            for scope,group in [('all',s['results'])]+list(s['by_scene'].items()):
                for model,v in group.items():csvrows.append(dict(layer=layer,reuse=mode,scope=scope,model=model,**v))
        lines.append('')
    lines+=['## 新噪声相对旧噪声的PSNR变化（同姿态配对）','','| reuse | 方法 | 新−旧 dB |','|---|---|---:|']
    for mode in ['off','on']:
        for name,a in summaries['oldnoise'][mode]['results'].items():
            b=summaries['newnoise'][mode]['results'][name]
            lines.append(f'| {mode} | {name} | {b["psnr"]-a["psnr"]:+.4f} |')
    lines+=['','新姿态改变画面内容，不能把其绝对PSNR与旧姿态之差直接归因为泛化退化。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (ROOT/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)

def main():
    while True:
        statuses=[read(ROOT/f'gpu{i}-status.json') for i in range(2)]
        assert all(s['stage']!='failed' for s in statuses),statuses
        if all(s['stage']=='complete' for s in statuses):break
        write(ROOT/'status.json',dict(stage='capture-and-preprocess',workers=statuses,unix=time.time()));time.sleep(15)
    write(ROOT/'status.json',dict(stage='acceptance',unix=time.time()));accept()
    for layer in ['newnoise','newpose']:
        jobs=[]
        for i,mode in enumerate(['off','on']):
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=GPUS[i]
            log=(ROOT/'logs'/f'evaluate-{layer}-{mode}.log').open('x')
            command=[PY,'-B','-u',str(ROOT/'evaluate.py'),layer,mode]
            write(ROOT/'logs'/f'evaluate-{layer}-{mode}-command.json',dict(command=command,gpu=GPUS[i]))
            jobs.append((subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT),log))
        while any(p.poll() is None for p,f in jobs):
            write(ROOT/'status.json',dict(stage='evaluation',layer=layer,jobs=[dict(pid=p.pid,exit_code=p.poll()) for p,f in jobs],unix=time.time()));time.sleep(10)
        for p,f in jobs:f.close();assert p.returncode==0,(layer,p.returncode)
    report();write(ROOT/'status.json',dict(stage='complete',unix=time.time(),report=str(ROOT/'REPORT.md')))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'status.json',dict(stage='failed',error=repr(e),traceback=traceback.format_exc(),unix=time.time()));raise
