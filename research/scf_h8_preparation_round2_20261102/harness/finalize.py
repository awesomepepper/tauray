import json,statistics,subprocess,hashlib,shutil,argparse
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data');D=R/'research/scf_h8_preparation_round2_20261102'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--candidate',choices=['cpufresh','ordered','fastfresh'],required=True);args=ap.parse_args()
 data=read(P/'results.json');rows=data['fullframe'];main=[x for x in rows if x['group']=='final'];extra=[x for x in rows if x['group']=={'ordered':'ordered-final','fastfresh':'fast-final'}.get(args.candidate,'unused')]
 assert len(main)==28
 selected=[x for x in main if x['mode'] in ('baseline','cpu','rt')]+(extra if args.candidate!='cpufresh' else [x for x in main if x['mode']=='cpufresh'])
 assert len(selected)==28
 before=read(P/'before.json');assert all(sha(R/f)==h for f,h in before['files'].items())
 quality={str(d):read(d/'parity.json') for d in (P/'live').glob('*/*') if (d/'complete.json').exists() and not d.name.endswith('-rt')}
 assert all(q['passed'] and q['quality_guard_passed'] and q['output_writeback_exact'] for q in quality.values())
 tails=[x for x in rows if x['group']=='tails']
 assert len(tails)==6 and {x['scene'] for x in tails}=={'kitchen','living-room','staircase'}
 accepted=[read(Path(x['path'])/'parity.json') for x in selected if x['mode'] in (args.candidate,'cpu')]+[read(Path(x['path'])/'parity.json') for x in tails if x['mode']==args.candidate]
 delta=[d for q in accepted for d in q['delta']]
 worst=dict(hdr_relative_degradation=max([0.]+[x['hdr_relative'] for x in delta]),hdr_relative_absolute=max(abs(x['hdr_relative']) for x in delta),psnr_loss=max([0.]+[-x['psnr_delta'] for x in delta]),psnr_absolute=max(abs(x['psnr_delta']) for x in delta),ssim_loss=max([0.]+[-x['ssim_delta'] for x in delta]),ssim_absolute=max(abs(x['ssim_delta']) for x in delta),grid_max=max(q['geometry_max']['grid'] for q in accepted))
 assert all(q['exact'][k] for q in accepted for k in ('input','exposure','cp','valid','visibility'))
 counters={x['path']:read(Path(x['path'])/'camera-cache.json') for x in selected if x['mode']!='rt'}
 assert all(counters[x['path']]['hits']==0 and counters[x['path']]['misses']>=120 for x in selected if x['mode']==args.candidate)
 assert all(counters[x['path']]['hits']>=119 and counters[x['path']]['misses']==1 for x in selected if x['mode']=='cpu')
 metrics=['render_ms','prepare_ms','forward_ms','post_ms','display_ms','other_ms','frame_ms'];modes=['baseline',args.candidate,'cpu','rt']
 avg={m:{k:statistics.mean(x[k] for x in selected if x['mode']==m) for k in metrics} for m in modes}
 resume=read(P/'training-resumed.json') if (P/'training-resumed.json').exists() else None
 result=dict(complete=bool(resume and resume['verified']),measurements_complete=True,candidate=args.candidate,average=avg,main=selected,tails=tails,all_candidates=rows,quality_worst=worst,quality=quality,camera_counters=counters,training_resume=resume)
 (P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 audit=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),harness={str(p):sha(p) for p in P.glob('*.py')},native_build={p.name:read(p) for p in (P/'build').glob('*.so.json')},preexisting_edits_unchanged=before['files'],pause=read(P/'training-paused.json'),commands={str(p):read(p) for p in (P/'live').glob('*/*/command.json')},metadata={str(p):read(p) for p in (P/'live').glob('*/*/metadata.json')})
 (P/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 lines=['H8 online preparation round 2, 2026-11-02 Asia/Shanghai','Raw audit: '+str(P),'Code before report commit: '+audit['code_commit'],
 'Ordinary SCF H8->H8 WideCanvas reuse-on epoch2000; NOT LocalSkip/direct. Same frozen weights, rendering flags, scene lighting and FP16 network/FP64 surface geometry.',
 'Main: seven scenes x p00 x four methods, GPU0 RTX A6000, 1680x1760/eye. GPU1 idle; training paused at a full checkpoint.',
 'Each task:16 warmup,80 unprofiled headline frames,20 event-profiled frames,4 CUPTI traces. Equal scene weights. Per-scene P95, not an average-pose or historical RT substitution.',
 'RT Balanced was remeasured here with the same external acknowledgement-before-telemetry ordering. RT execute includes internal exposure and input/output transforms; it is not pure network time.',
 'All renderer poses are fixed for repeatable timing. The fresh candidate deliberately misses camera cache on EVERY frame, including measured frames; it measures recomputation cost without benefiting from fixed-pose reuse. Separate CPU cache-hit column is ONLY for bit-identical current camera metadata. Real changed-camera correctness was additionally tested, not inferred from these static renders.',
 '', 'ACCEPTED / LIMITATIONS',
 'Raw input cleaning fused into exposure and pack; bitwise frontend tests include NaN/Inf, negative values, signed zeros and strided layouts. Initial signed-zero prototype failed and was corrected; rejected library retained.',
 'CPU FP32 SVD/inverse is an opt-in numerical variant, NOT GPU-bit-identical. Original strict 1e-6 matrix test FAILED: max difference1.7285347e-6 over64 changed-camera cases. Failure log and original test retained. CPU implementation tests compare to its NumPy definition; they are not a claim that the failed GPU threshold passed.',
 'Accepted real-frame gates: identical inputs/exposure/valid/visibility; grid max<1e-4; HDR degradation<0.5%,PSNR loss<0.01dB,SSIM loss<0.0001. Absolute HDR changes>0.1% remain strict warnings. Earlier original-eager-vs-optimized warnings are not erased.',
 'Optional exact camera cache checks all128 current metadata values and dimensions. No pose prediction, stale depth/map reuse or relaxed visibility thresholds.',
 'Candidate: '+args.candidate,
 'Ordered variant, if selected: queue independent current-pixel exposure/pack before CPU camera work; same CUDA stream, same-frame dependencies and checked output fence retained. Timing substage attribution changes with overlap, but the full prepare and real frame include the critical-path work.',
 'H8 visibility footprint row index corrected from b[k*8+4] to b[k*4+2]. Standard/modified inverse-projection and invalid-data regressions match the reference exactly; this is not a claim all historical images were wrong.',
 'Small camera CUDA Graph REJECTED: current SVD backend disallows capture. Original graph test process exited; subsequent GPU work used fresh processes. Do not enable the prototype.',
  'Visibility block-size trial REJECTED: real staircase output identical, but median128=0.22294ms,64=0.22599ms,256=0.25298ms. Original128 retained; isolated diagnostic, not a whole-frame result.',
  'Frontend-first scheduling had mixed full-frame results: repeated kitchen fresh147.771ms vs ordered148.982ms (slower), living-room fresh148.422ms vs ordered147.681ms (faster). No per-scene cherry-picked mode switching. If candidate is not ordered, do not enable this scheduling trial.',
  'Fixed tensor views / single metadata parse are mathematically identical to the CPU reference, but did not establish additional real-frame benefit in screening (fastfresh kitchen prepare3.328ms, frame148.821ms vs fresh repeat prepare3.411ms, frame147.771ms). They remain optional, NOT enabled by final cpufresh mode.',
  'This round stops after tested lower-risk branches failed to produce stable additional frame gains or were unsupported. This is a practical tested boundary, not a proof that a different native camera backend or renderer interface could never improve performance.',
 '', 'REAL FRAME PHASES: ms/stereo frame','phase | '+' | '.join(modes)]
 for k in metrics:lines.append(k+' | '+' | '.join(f'{avg[m][k]:.5f}' for m in modes))
 lines+=['','PER-SCENE: mean/P95 ms | '+' | '.join(modes)]
 for scene in SCENES:
  values=[]
  for m in modes:
   x=next(x for x in selected if x['scene']==scene and x['mode']==m);values.append(f'{x["frame_ms"]:.5f}/{x["p95_ms"]:.5f}')
  lines.append(scene+' | '+' | '.join(values))
 lines+=['','SECOND-POSE CHECKS (not added to the seven-scene mean)']
 for x in tails:lines.append(f'{x["scene"]} {x["pose"]} {x["mode"]}: frame={x["frame_ms"]:.5f}, P95={x["p95_ms"]:.5f}, prepare={x["prepare_ms"]:.5f}')
 lines+=['','QUALITY WORST (accepted main and second-pose candidates)',json.dumps(worst,indent=2),'','TRAINING RESTORE',json.dumps(resume,indent=2) if resume else 'Pending.',
 '','No claim of mathematical optimality or universal dynamic-camera performance. Keep GPU-midpoint path available for stricter equivalence. Existing other launchers are not silently redirected.',
 'All21 preexisting dirty/untracked model/training files preserved byte-for-byte. No Git push. Event intervals include host scheduling gaps; do not add GPU-busy traces to them.']
 (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n');D.mkdir(exist_ok=True);(D/'harness').mkdir(exist_ok=True);(D/'build-audit').mkdir(exist_ok=True)
 for name in ['RESULTS.txt','results.json','summary.json','audit.json','fullframe.csv','event-stages.csv','gpu-busy.csv','visibility-regression.json','visibility-tuning.json','unit-initial.txt','unit-graph.txt','unit-cpu.txt','unit-accepted.txt','gpu-unit-tests.txt','training-paused.json','training-resumed.json']:
  if (P/name).exists():shutil.copy2(P/name,D/name)
 for p in list(P.glob('*.py'))+list(P.glob('*.sh')):shutil.copy2(p,D/'harness'/p.name)
 for p in (P/'build').iterdir():
  if p.is_file() and p.suffix in ('.json','.cu'):shutil.copy2(p,D/'build-audit'/p.name)
 print(json.dumps(dict(average=avg,quality=worst,report=str(D/'RESULTS.txt')),indent=2))
if __name__=='__main__':main()
