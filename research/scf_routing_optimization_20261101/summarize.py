import csv, hashlib, json, statistics, subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
scenes=('kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room')
records=[json.loads((P/f'quality-{s}-{p}-g1.json').read_text()) for s in scenes for p in ('p00','p08')]
assert all(v['quality_pass'] for d in records for v in d['variants'].values())
stages=list(records[0]['variants']['base']['stages'])
mean=statistics.mean
summary=dict(samples=len(records),eyes=2*len(records),unit=json.loads((P/'unit.json').read_text()),
    model='SCF H4->H4 WideCanvas reuse-on epoch 2000',checkpoint_sha256=records[0]['checkpoint'],
    method='mean of per-sample CUDA-event medians; 10 staged / 20 whole-forward repetitions, 6 warmups',
    online_preparation='unchanged; outside forward timing',fullframe_measured=False,
    stage_ms={k:{v:mean(d['variants'][v]['stages'][k] for d in records) for v in ('base','splat','gather','both')} for k in stages},
    forward_ms={v:mean(d['variants'][v]['timing']['median'] for d in records) for v in ('base','splat','gather','both')},
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True))
delta=[]
for d in records:
    for eye,(b,a) in enumerate(zip(d['reference'],d['variants']['both']['metrics'])):
        delta.append(dict(scene=d['scene'],pose=d['pose'],eye=eye,hdr_relative=abs(a['hdr_rmse']/b['hdr_rmse']-1),
                          hdr_absolute=abs(a['hdr_rmse']-b['hdr_rmse']),psnr_absolute=abs(a['psnr']-b['psnr']),ssim_absolute=abs(a['ssim']-b['ssim'])))
summary['worst_quality_delta']={k:max(delta,key=lambda d:d[k]) for k in ('hdr_relative','hdr_absolute','psnr_absolute','ssim_absolute')}
summary['quality_mean']={v:{k:mean(m[k] for d in records for m in d['variants'][v]['metrics']) for k in ('hdr_rmse','psnr','ssim')} for v in ('base','both')}
summary['scene_ms']={s:{k:{v:mean((d['variants'][v]['timing']['median'] if k=='forward' else d['variants'][v]['stages'][k]) for d in records if d['scene']==s) for v in ('base','both')} for k in ('splat','gather','forward')} for s in scenes}
summary['source_sha256']={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'research/stereo_oidn/stereo_oidn/inference_routing.py',R/'research/stereo_oidn/stereo_oidn/native_inference/routing.cu',R/'tools/build_scf_routing.py']}
summary['build']=json.loads((P/'librepo-routing.so.json').read_text())
summary['upstream']=json.loads((P/'audit.json').read_text())['upstream']
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (P/'stages.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['scene','pose','variant',*stages,'forward_ms'])
    for d in records:
        for v,r in d['variants'].items():w.writerow([d['scene'],d['pose'],v,*[r['stages'][k] for k in stages],r['timing']['median']])
print(json.dumps({k:v for k,v in summary.items() if k not in ('unit','source_sha256','build','upstream')},indent=2))
