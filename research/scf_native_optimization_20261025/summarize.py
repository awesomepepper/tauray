import json,statistics,hashlib,csv,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
p=argparse.ArgumentParser();p.add_argument('--candidate',default='split-pad+outer');a=p.parse_args()
cases=[(s,p) for s in ('kitchen','bathroom','living-room') for p in ('p00','p08')]
details=[];stages=[];deltas=[];relative=[];allrows=[]
for scene,pose in cases:
    b=json.loads((P/'results'/f'final-{scene}-{pose}-compiled.json').read_text())
    n=json.loads((P/'results'/f'final-{scene}-{pose}-{a.candidate}.json').read_text())
    assert b['complete'] and n['complete'] and b['quality_pass'] and n['quality_pass'],(scene,pose,'validation failed')
    assert b['checkpoint_sha256']==n['checkpoint_sha256'] and b['sample']==n['sample']
    details.append(dict(scene=scene,pose=pose,before_ms=b['total']['mean']['gpu_ms'],after_ms=n['total']['mean']['gpu_ms']))
    for eye,(r,y) in enumerate(zip(n['per_eye_reference'],n['per_eye_metrics'])):
        d={k:y[k]-r[k] for k in r};deltas.append(d)
        relative.append(abs(d['hdr_rmse'])/max(r['hdr_rmse'],1e-12))
    for k in ('encode','importance','splat','fusion','center_trunk','gather','upsample_join','decode_h2','decode_h1'):
        allrows.append(dict(scene=scene,pose=pose,stage=k,before_ms=b['staged']['mean'][k],after_ms=n['staged']['mean'][k]))
for name in dict.fromkeys(r['stage'] for r in allrows):
    rr=[r for r in allrows if r['stage']==name];b=statistics.mean(r['before_ms'] for r in rr);n=statistics.mean(r['after_ms'] for r in rr)
    stages.append(dict(stage=name,before_ms=b,after_ms=n,reduction_percent=100*(1-n/b)))
by_scene=[]
for scene in dict.fromkeys(r['scene'] for r in details):
    rr=[r for r in details if r['scene']==scene];b=statistics.mean(r['before_ms'] for r in rr);n=statistics.mean(r['after_ms'] for r in rr)
    by_scene.append(dict(scene=scene,before_ms=b,after_ms=n,reduction_percent=100*(1-n/b)))
b=statistics.mean(r['before_ms'] for r in details);n=statistics.mean(r['after_ms'] for r in details)
sources=[*P.glob('*.py'),REPO/'research/stereo_oidn/stereo_oidn/inference_tail.py',REPO/'research/stereo_oidn/stereo_oidn/inference_blocks.py',REPO/'research/stereo_oidn/stereo_oidn/inference_aligned_tail.py']
result=dict(complete=True,candidate=a.candidate,cases=details,by_scene=by_scene,stages=stages,total=dict(before_ms=b,after_ms=n,reduction_percent=100*(1-n/b),speedup=b/n),
    max_per_eye_abs_delta={k:max(abs(d[k]) for d in deltas) for k in deltas[0]},max_per_eye_relative_hdr_rmse_delta=max(relative),
    sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    note='Same GPU0 A6000, FP16, TF32 disabled, 40 samples after 10 warmups. Six stereo inputs, same checkpoint. Forward only, no online prep or rendering. No reduced-accumulator fastMath experiment.')
result['selection']='Encoder: fused cuDNN conv+bias+ReLU. Tail: prepacked weights, zero-pad 73 to 80 channels, preserve FP16 rounding before bias. Explicit concat remains; H2 decoder and center path unchanged.'
result['candidates']=[]
for v in ('compiled','aligned','split-pad','split-pad+outer','aligned+encode'):
    rr=[json.loads(p.read_text()) for p in (P/'results').glob('final-*-'+v+'.json')]
    if rr:result['candidates'].append(dict(variant=v,cases=len(rr),quality_pass_count=sum(r['quality_pass'] for r in rr),mean_ms=statistics.mean(r['total']['mean']['gpu_ms'] for r in rr)))
result['graph_comparison']={}
for name in ('baseline','aligned-encode'):
    f=P/f'graph-{name}.json'
    if f.exists():
        d=json.loads(f.read_text());result['graph_comparison'][name]=dict(replay_ms=d['replay']['mean']['gpu_ms'],with_gpu_copy_ms=d['replay_with_gpu_buffer_copy']['mean']['gpu_ms'],dynamic_input_geometry_rmse=d['dynamic_input_geometry_rmse'],scope='kitchen p00 only')
(P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (P/'stages.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
lines=['SCF H4->H4 WideCanvas reuse-on: OIDN-inspired cuDNN inference optimization',result['note'],
       'This is NOT the native OIDN RT API and does not change the trained weights.',
       'Baseline is the previous compiled PyTorch adapter, remeasured in this experiment.',
       'Quality gates apply separately to BOTH eyes: PSNR abs delta <0.01 dB, SSIM <0.0001, HDR RMSE <max(1e-5,baseline*0.001).',
       'Selected candidate: '+a.candidate,result['selection'],'', 'stage,before_ms,after_ms,reduction_percent']
lines += [f"{r['stage']},{r['before_ms']:.4f},{r['after_ms']:.4f},{r['reduction_percent']:.2f}" for r in stages]
lines += ['',json.dumps(result['total']),json.dumps(result['max_per_eye_abs_delta']),
          'The central-trunk fused candidate is NOT selected: random-feature unit test exceeded original pointwise tolerance.',
          'The outer-block fusion candidate is NOT accepted: bathroom/living-room HDR RMSE exceeded the fixed quality gate.',
          'Rejected concat-replacement candidates use split convolution and fused residual-add/bias/ReLU; cuDNN output is not claimed to alias the first branch in place.',
          'Graph experiments, when present, are single kitchen p00 with stable buffers; GPU-buffer copy costs reported separately.',
          'Per-stage and whole-forward timings are independent measurements; their sums can differ slightly.']
lines += ['', 'CANDIDATES',json.dumps(result['candidates']), 'CUDA GRAPH (single kitchen p00 only)',json.dumps(result['graph_comparison'])]
(P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps(result,indent=2))
