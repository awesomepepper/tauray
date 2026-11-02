import json,statistics,subprocess,hashlib,shutil,csv,time
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data');D=R/'research/scf_h8_preparation_optimization_20261102'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=read(P/'results.json');main=[x for x in r['fullframe'] if (x['group']=='final' and x['mode']=='baseline') or x['group']=='telemetry-check'];tails=[x for x in r['fullframe'] if (x['group']=='tails' and x['mode']=='baseline') or x['group']=='telemetry-tails']
 assert len(main)==14 and len(tails)==4
 before=read(P/'before.json');assert all(sha(R/f)==h for f,h in before['files'].items())
 quality={str(d):read(d/'parity.json') for group in ('final','tails','telemetry-check','telemetry-tails') for d in (P/'live'/group).iterdir()}
 assert all(v['passed'] and v['quality_guard_passed'] and v['output_writeback_exact'] for v in quality.values())
 deltas=[d for path,q in quality.items() if path.endswith('-telemetry') for d in q['delta']]
 worst=dict(hdr_relative_absolute=max(abs(x['hdr_relative']) for x in deltas),hdr_relative_degradation=max([0.]+[x['hdr_relative'] for x in deltas]),psnr_absolute=max(abs(x['psnr_delta']) for x in deltas),ssim_absolute=max(abs(x['ssim_delta']) for x in deltas))
 metrics=['frame_ms','render_ms','prepare_ms','forward_ms','post_ms','display_ms','other_ms']
 avg={m:{k:statistics.mean(x[k] for x in main if x['mode']==m) for k in metrics} for m in ('baseline','telemetry')}
 result=dict(complete=True,average_p00_seven_scenes=avg,main=main,tails=tails,quality_worst=worst,quality=quality,
  dynamic_camera=read(P/'camera-dynamic-tests.json'),graph_rejected=read(P/'graph-trial-failed.json'),
  training_resume=read(P/'training-resumed.json') if (P/'training-resumed.json').exists() else None)
 (P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 sources={str(p):sha(p) for p in P.glob('*.py')}
 audit=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),harness=sources,
  native_build=read(P/'build/libwriteback.so.json'),preexisting_edits_unchanged=before['files'],pause=read(P/'training-paused.json'),
  commands={str(p):read(p) for p in (P/'live').glob('*/*/command.json')},
  metadata={str(p):read(p) for p in (P/'live').glob('*/*/metadata.json')},
  invalid_initial_metadata_comparison='failed/metadata-comparison-kitchen: initial harness compared auxiliary camera metadata as well as matrices; corrected to verify the same four actual projection/view matrices as the preceding suite. No performance/quality result from failed setup reused.')
 (P/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 lines=['H8 online preparation and scheduling optimization, 2026-11-02 Asia/Shanghai',
  'Raw audit: '+str(P),'Code before report commit: '+audit['code_commit'],
  'Ordinary trained SCF H8->H8 WideCanvas reuse-on epoch2000; NOT LocalSkip/direct.',
  'RTX A6000 GPU0, 1680x1760/eye, original rendering settings/weights/precision unchanged.',
  'Main: 7 scenes x p00 x old/new; tail validation: kitchen/living-room x p08 x old/new.',
  'Each task: 16 warmup +80 headline frames +20 CUDA-event instrumented frames +4 CUPTI frames.',
  'Main average gives equal weight to seven scenes at p00. p08 tail results are separate, not silently overweighted.',
  'Baseline is freshly measured previous-optimized implementation, including its original per-frame ratio upload.',
  'These are not the previous report 7x2-pose numbers; no fresh native RT benchmark this round.',
  '', 'ACCEPTED',
  '1. Current-frame camera metadata validation/packing; omit CPU midpoint inverse immediately overwritten by GPU result.',
  '2. Preserve GPU SVD/determinant/inverse arithmetic; compile dispatch, inv_ex error checked at frame fence, event-guarded pinned upload storage.',
  '3. Reuse immutable canvas ratio; invalidate on device/dtype/image/canvas shape change. No pose/depth/exposure/map reuse.',
  '4. Fused finite check + output writeback, async pinned-host status read at existing fence BEFORE renderer acknowledgement.',
  '5. Acknowledge only after GPU completion and successful error checks; move timing-query/log-format/flush bookkeeping after acknowledgement, overlapping the next render.',
  'Final candidate is telemetry mode. The preceding all-mode results, including its living-room p00 regression, remain in results.json; no scene-specific mode selection.',
  '', 'NOT ADOPTED / STOPPING CRITERION',
  'CUDA Graph: dynamic inputs/cameras updated correctly, but output consistency guard failed (max HDR difference 0.7834 vs paired eager repeat 0.00835 in one case). This is not proof of a large whole-image metric loss, but insufficient evidence to accept.',
  'GC suppression/deferred GC: no measured in-frame collections in the initial sample, no reliable additional benefit; do not disable GC in deployment.',
  'Worker CPU affinity (NUMA0 CPUs8-11): worse P95, no reliable overall benefit; no system-wide affinity/governor changes.',
  'Single-thread trial: no reliable gain. Preliminary threads1 OMP/MKL environment also reached renderer; rejected, not used in final comparison.',
  'Remaining possible work requires another backend/scheduling design. No claim of mathematical optimality; this round stops at the best quality-validated combination after these branches failed to improve it safely.',
  '', 'REAL FRAME PHASES: seven-scene p00 means, ms/stereo frame',
  'phase | before | after']
 for k in metrics:lines.append(f'{k} | {avg["baseline"][k]:.5f} | {avg["telemetry"][k]:.5f}')
 lines+=['','PER-SCENE MAIN: scene | before frame | after frame | before P95 | after P95']
 for scene in SCENES:
  b=next(x for x in main if x['scene']==scene and x['mode']=='baseline');a=next(x for x in main if x['scene']==scene and x['mode']=='telemetry')
  lines.append(f'{scene} | {b["frame_ms"]:.5f} | {a["frame_ms"]:.5f} | {b["p95_ms"]:.5f} | {a["p95_ms"]:.5f}')
 lines+=['','SECOND-POSE TAIL CHECK: scene | before frame | after frame | before P95 | after P95']
 for scene in ('kitchen','living-room'):
  b=next(x for x in tails if x['scene']==scene and x['mode']=='baseline');a=next(x for x in tails if x['scene']==scene and x['mode']=='telemetry')
  lines.append(f'{scene} p08 | {b["frame_ms"]:.5f} | {a["frame_ms"]:.5f} | {b["p95_ms"]:.5f} | {a["p95_ms"]:.5f}')
 lines+=['','QUALITY',
  'Every final/tail task: exact network inputs, exposure, cp/cv, grid/valid/depth/visibility; actual external-buffer writeback equals computed output.',
  '64 changed stereo-camera cases also matched all old GPU camera matrices exactly.',
  'Each case compares 8 repeat old/new forwards on the SAME freshly rendered input and verified target/camera identity. Network numerical operators/weights unchanged, but original atomic accumulation remains nondeterministic.',
  '0.1% absolute HDR changes are retained as strict warnings; safety stop is >0.5% HDR degradation, >0.01dB PSNR loss or >0.0001 SSIM loss. Do not conflate this with bit-identical image outputs.',
  'Worst candidate-vs-previous-optimized changes: '+json.dumps(worst),
  'Prior report original-eager-vs-optimized H8 numerical warning (including 0.158% HDR degradation) is NOT erased by this round.',
  'GPU unit checks: see gpu-unit-tests.txt; finite NaN/Inf and inverse-error injection must reject acknowledgement.',
  '', 'TRAINING RESTORE',json.dumps(result['training_resume'],indent=2) if result['training_resume'] else 'Pending.',
  '', 'Measured headline frames exclude profiling. CUDA-event scopes include scheduling gaps; GPU-busy traces exclude them. Do not add these two scopes together.',
  'All 21 preexisting dirty/untracked model/training files preserved byte-for-byte. No Git push.']
 (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
 D.mkdir(exist_ok=True);(D/'harness').mkdir(exist_ok=True)
 for name in ['RESULTS.txt','results.json','summary.json','audit.json','fullframe.csv','event-stages.csv','gpu-busy.csv','camera-dynamic-tests.json','camera-trials.json','graph-trial-failed.json','gpu-unit-tests.txt','training-paused.json','training-resumed.json']:
  if (P/name).exists():shutil.copy2(P/name,D/name)
 for p in P.glob('*.py'):shutil.copy2(p,D/'harness'/p.name)
 print(json.dumps(dict(average=avg,quality=worst,report=str(D/'RESULTS.txt')),indent=2))
if __name__=='__main__':main()
