import json,statistics,csv,hashlib,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
cases=[(s,p) for s in ('kitchen','bathroom','living-room') for p in ('p00','p08')]
parser=argparse.ArgumentParser();parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
planned=cases.copy()
if args.allow_partial:
    cases=[(s,p) for s,p in cases if all((P/'validation'/f'final-{s}-{p}-{v}.json').exists() for v in ('baseline','compiled'))]
rows=[];details=[];quality=[];relative_hdr=[]
for scene,pose in cases:
    pair={v:json.loads((P/'validation'/f'final-{scene}-{pose}-{v}.json').read_text()) for v in ('baseline','compiled')}
    assert all(d['complete'] and d['quality_pass'] for d in pair.values())
    details.append(dict(scene=scene,pose=pose,baseline_ms=pair['baseline']['total']['mean']['gpu_ms'],optimized_ms=pair['compiled']['total']['mean']['gpu_ms']))
    quality.append(pair['compiled']['metric_deltas'])
    relative_hdr.append(abs(pair['compiled']['metric_deltas']['hdr_rmse'])/max(pair['compiled']['reference_metrics']['hdr_rmse'],1e-12))
    for stage in pair['baseline']['stages']:
        rows.append(dict(scene=scene,pose=pose,stage=stage,before_ms=pair['baseline']['staged']['mean'][stage],after_ms=pair['compiled']['staged']['mean'][stage]))
stages=[]
for name in pair['baseline']['stages']:
    rr=[r for r in rows if r['stage']==name]
    before=statistics.mean(r['before_ms'] for r in rr);after=statistics.mean(r['after_ms'] for r in rr)
    stages.append(dict(stage=name,before_ms=before,after_ms=after,reduction_percent=100*(1-after/before)))
before=statistics.mean(d['baseline_ms'] for d in details);after=statistics.mean(d['optimized_ms'] for d in details)
result=dict(complete=len(cases)==len(planned),planned_cases=planned,completed_cases=cases,cases=details,stages=stages,total=dict(before_ms=before,after_ms=after,reduction_percent=100*(1-after/before),speedup=before/after),
            max_abs_metric_delta={k:max(abs(q[k]) for q in quality) for k in quality[0]},
            max_relative_hdr_rmse_delta=max(relative_hdr),
            source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')},
            checkpoint=pair['compiled']['checkpoint'],checkpoint_sha256=pair['compiled']['checkpoint_sha256'])
result['by_scene']=[]
for scene in dict.fromkeys(d['scene'] for d in details):
    rr=[d for d in details if d['scene']==scene]
    b=statistics.mean(d['baseline_ms'] for d in rr);a=statistics.mean(d['optimized_ms'] for d in rr)
    result['by_scene'].append(dict(scene=scene,pairs=len(rr),before_ms=b,after_ms=a,reduction_percent=100*(1-a/b)))
(P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (P/'stage-timings.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['SCF H4->H4 WideCanvas reuse-on forward optimization',
      'GPU0 RTX A6000; FP16; TF32 disabled; PyTorch 2.8.0+cu126.',
      f'Completed inputs: {cases}; planned: {planned}. 1680x1760 per eye.',
      'PARTIAL: GPU devices disappeared during follow-up validation; training remains safely paused at epoch 1193.' if len(cases)<len(planned) else 'All planned cases completed.',
      'Canvas 2704x1760. Same epoch-2000 checkpoint and input/geometry for both paths.',
      '40 synchronized CUDA-event measurements after 10 warmups per case/path; arithmetic means, equal case weights.',
      'Serial GPU0 testing with training paused; baseline/optimized order alternated between cases.',
      'Forward only: excludes loading, compile cold start, online preparation, inverse PU and rendering.',
      'Baseline: original-equivalent staged eager. Optimized: packed gather + batched symmetric fusion + compile subgraphs.',
      'FP32 splat/geometry arithmetic retained. No changed weights or approximated geometry.',
      'Stage timings are a separate instrumented pass; not required to sum exactly to the independently measured total.',
      '', 'stage,before_ms,after_ms,reduction_percent']
text += [f"{r['stage']},{r['before_ms']:.4f},{r['after_ms']:.4f},{r['reduction_percent']:.2f}" for r in stages]
text += ['',json.dumps(result['total']), 'Max absolute quality deltas vs original: '+json.dumps(result['max_abs_metric_delta']),
         'Quality is numerically close, not bit-identical; splat atomics and convolution rounding are nondeterministic.',
         'Adapter: optimized_forward.py (inference only, not globally enabled in frozen renderer/training).',
         'Additional CUDA Graph result is a single kitchen sample, fixed-address GPU buffers, excludes buffer update cost; not primary result.',
         'Rejected candidates: explicit channels-last and custom Triton gather were slower.',
         'Raw samples and source hashes: validation/*.json; source/checkpoint hashes: summary.json.']
(P/'RESULTS.txt').write_text('\n'.join(text)+'\n')
print(json.dumps(result,indent=2))
