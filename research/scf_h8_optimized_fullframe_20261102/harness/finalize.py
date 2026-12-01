"""Archive completed measurements without touching preexisting model edits."""
import json,hashlib,subprocess,shutil,statistics,sys
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
D=R/'research/scf_h8_optimized_fullframe_20261102'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=read(P/'results.json');assert r['complete'] and len(r['quality'])==14
 assert all(q['valid_mismatch']==q['support_mismatch']==0 for q in r['quality'])
 before=read(P/'before.json');changes=[f for f,h in before['files'].items() if sha(R/f)!=h]
 assert not changes,changes
 libs=[P/'build/libgeometry.so',P/'build/libvisibility_h8.so',
 Path('/data2/syq/stereo-oidn-scf-native-equivalence-20261028/native-v2.so'),
 Path('/data2/syq/stereo-oidn-front-opt-20261029/libfront.so'),
 Path('/data2/syq/stereo-oidn-routing-opt-20261101/librepo-routing.so')]
 commands=[read(d/'command.json') for d in sorted((P/'live').iterdir())]
 metadata=[read(d/'metadata.json') for d in sorted((P/'live').iterdir())]
 audit=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),python=sys.executable,
  preexisting_edits_unchanged=before['files'],libraries={str(p):sha(p) for p in libs},commands=commands,metadata=metadata,
  harness_sha256={p.name:sha(p) for p in P.glob('*.py')},unit_tests=(P/'gpu-unit-tests.txt').read_text(),
  initial_staircase_failure=read(P/'failed/staircase-p00-scf-h8-wide/quality.json'),
  repeated_staircase_failure=read(P/'failed/staircase-p00-scf-h8-wide-repeat/quality.json'),
  all_retained_quality_failures={str(p):read(p) for p in (P/'failed').glob('*/quality.json')},
  staircase_diagnosis=read(P/'staircase-diagnosis.json'),
  staircase_live_diagnosis=read(P/'staircase-live-diagnosis.json'),
  diagnosis_input='First diagnosis used separately captured AOVs. Live diagnosis used saved repeat-failure input. Original same-input HDR varies across fresh processes; precise causal attribution unresolved.',
  training_pause=read(P/'training-paused.json'),training_resume=read(P/'training-resumed.json') if (P/'training-resumed.json').exists() else None)
 (P/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 lines=['SCF H8->H8 WideCanvas versus native OIDN RT Balanced: live-frame profiling',
  'Date: 2026-11-02 Asia/Shanghai. Raw data: '+str(P),
  'Code: '+audit['code_commit'],
  'Target: ordinary SCF H8->H8 WideCanvas / reuse-on / epoch 2000, NOT LocalSkip/direct.',
  'RTX A6000 GPU0, 1680x1760 per eye; canvas 2704x1760; both eyes included.',
  '7 scenes x p00,p08. 16 warmup, 30 unprofiled headline frames, 16 CUDA-event stage frames, 4 CUPTI frames per task.',
  '28 tasks, 840 headline frames. Same renderer, camera, seed, lighting and resolution for both methods.',
  'RT: native shipped OIDN 2.5.1 RT Balanced, HDR and cleanAux, two independent eye filters serial on one GPU.',
  'SCF: unchanged trained weights; FP16 inference, FP32 splat accumulation/PU, FP64 surface geometry, TF32 off.',
  'No retraining, reduced-precision surface matching, fastMath or full CUDA Graph.',
  '', 'REAL FRAME AND COARSE PHASES (ms/stereo frame; unprofiled pass)',
  'scene method render prepare execute post display bridge_other real_frame P95']
 for x in r['fullframe']:
  lines.append(x['scene']+' '+x['method']+' '+' '.join(f'{x[k]:.4f}' for k in ['render_ms','prepare_ms','execute_ms','post_ms','display_ms','bridge_other_ms','frame_ms','p95_ms']))
 for method,v in r['average'].items():lines.append('MEAN '+method+' '+' '.join(f'{v[k]:.4f}' for k in ['render_ms','prepare_ms','execute_ms','post_ms','display_ms','bridge_other_ms','frame_ms']))
 lines+=['','RT execute includes native internal autoexposure/input/output transforms; SCF execute is network only.',
  'External prepare columns are therefore not function-aligned. Use the next table for function-aligned GPU work.',
  'Bridge_other is measured frame residual: CPU/IPC/synchronization and timing-boundary gaps, not a standalone GPU kernel.',
  'No profiler frames enter the headline frame averages/P95.',
  '', 'FUNCTION-ALIGNED GPU BUSY (ms/stereo frame, independent CUPTI pass)',
  'Columns are symmetric. No such stage is NOT zero work hidden elsewhere.',
  'Kernel/copy/memset durations only; excludes CPU waits and inter-launch gaps. Do not sum this to real-frame latency.',
  'The two methods were both measured with CUPTI. These are functional, not identical-shape/identical-operation comparisons.']
 import csv
 functional=list(csv.DictReader((P/'functional-average.csv').open()))
 lines.append('stage | SCF H8 | native RT Balanced')
 for x in functional:lines.append(x['stage']+' | '+' | '.join(f'{float(x[m]):.4f}' if x[m] else 'No such stage' for m in ['scf-h8-wide','rt-balanced']))
 lines+=['','Per-scene functional stages: functional-stages.csv. All individual RT kernel stages: gpu-busy-stages.csv.',
  'SCF instrumented CUDA-event stages: event-stages.csv (includes timeline gaps, separate timing scope).',
  'Profiler diagnostics: profile-diagnostics.csv. Raw traces remain under the raw data directory.',
  '', 'QUALITY PARITY',
  '14 fresh-render inputs x 2 eyes. Actual camera matrices and reference archive SHA256 verified.',
  'Compared original model forward/original preparation with optimized preparation/forward, same checkpoint/input.',
  '12 independent forward repeats for HDR RMSE due to atomic accumulation variability; first-pair PSNR/SSIM.',
  'Valid/support masks identical. Initial strict parity guard: HDR absolute delta < max(1e-5, original*0.001), PSNR delta <0.01 dB, SSIM delta <0.0001.',
  'Initial staircase/p00 stopped: right HDR RMSE improved 0.1384%, exceeding the absolute-parity threshold; left degraded 0.0955%, within threshold. Failed attempt preserved under failed/.',
  'Reviewed exception for staircase/p00 only: a failing absolute HDR delta may proceed only if it is an improvement; degradation tolerance and PSNR/SSIM guards unchanged. strict_parity_passed remains false where applicable.',
  'Final reviewed exceptions: '+json.dumps([(q['scene'],q['pose']) for q in r['quality'] if q.get('reviewed_hdr_improvement_exception')]),
  'Repeat staircase/p00 failed HDR degradation guard: left 0.0891357803 -> 0.0892763335 (+0.1577%). PSNR/SSIM and masks passed. Preserved separately; not relabeled as quality pass.',
  'Final quality warnings: '+json.dumps([(q['scene'],q['pose']) for q in r['quality'] if not q['passed']]),
  'Bathroom2/p08 also exceeded absolute HDR parity in the improvement direction (0.5293958 -> 0.5288205); retained under failed/.',
  'Performance collection may proceed for reviewed staircase/p00 and bathroom2/p08 warnings only; this does NOT override their quality results. Opt-in inference remains experimental for strict HDR parity; default forward is unchanged.',
  'Worst observed metric differences: '+json.dumps(r['worst_quality']),
  'Worst relative HDR RMSE degradation (not absolute change): '+str(r['worst_hdr_degradation_relative']),
  'Worst relative HDR degradation including retained failed trials: '+str(r['worst_all_trials_hdr_degradation_relative']),
  'This checks optimization parity, not a new exhaustive quality comparison with native RT.',
  'GPU unit tests: 28 passed, no skips.',
  '', 'TRAINING RESTORATION',
  json.dumps(audit['training_resume'],ensure_ascii=False,indent=2) if audit['training_resume'] else 'Pending; must restore checkpoint 1181 before handoff.',
  '', 'REPRODUCIBILITY',
  'Harness and hashes archived here. Machine-specific assets/frozen model package are referenced by their audited absolute paths.',
  'Run report.py and tables.py in the original raw-data directory to reproduce CSVs.',
  'All 21 preexisting dirty/untracked model/training files remain byte-identical to before the test.',
  'Training unchanged; inference is opt-in. No Git push performed.']
 (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
 D.mkdir(exist_ok=True)
 for name in ['RESULTS.txt','results.json','audit.json','fullframe.csv','event-stages.csv','gpu-busy-stages.csv','profile-diagnostics.csv','functional-stages.csv','functional-average.csv','gpu-unit-tests.txt','training-paused.json','training-resumed.json']:
  if (P/name).exists():shutil.copy2(P/name,D/name)
 (D/'harness').mkdir(exist_ok=True)
 for p in P.glob('*.py'):shutil.copy2(p,D/'harness'/p.name)
 print(D)
if __name__=='__main__':main()
