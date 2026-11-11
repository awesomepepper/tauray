"""Generate reproducible tables; never substitute missing/failed experiments."""
import json, hashlib, subprocess, tarfile, statistics
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 data=read(P/'results.json');rows=data['fullframe'];checks={}
 assert len({(x['scene'],x['pose'],x['model'],x['mode']) for x in rows})==len(rows)
 if data['complete']:
  assert len(rows)==70 and len(data['averages'])==10
  assert all(x['scenes']==7 for x in data['averages'])
 assert all(q['quality_guard_passed'] and q['output_writeback_exact'] for q in data['quality'])
 with tarfile.open(P/'worktree-before.tar.gz') as archive:
  for member in archive:
   if member.isfile():
    before=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    checks[member.name]=dict(before=before,after=sha(R/member.name))
 assert all(v['before']==v['after'] for v in checks.values()),'pre-existing changes were modified'
 builds={}
 for folder in ('build','build-comparison'):
  for path in (P/folder).glob('*.so.json'):
   b=read(path);source=Path(b['command'][-3]).name
   assert sha(P/'build-source'/source)==b['source_sha256']
   assert sha(path.with_suffix(''))==b['library_sha256']
   builds[str(path)]=b
 audit=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
  preexisting_files=checks,builds=builds,harness={p.name:sha(p) for p in P.glob('*.py')},
  gpu1_training_not_paused=True,unit_h16=(P/'unit-h16.log').read_text(),
  unit_final=(P/'unit-final.log').read_text() if (P/'unit-final.log').exists() else None,
  optimization_patch=dict(path=str(P/'optimization.patch'),sha256=sha(P/'optimization.patch')))
 (P/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 lines=['SCF H16 and matched-model inference optimization / RTX A6000 GPU0',
  'STATUS: '+('COMPLETE' if data['complete'] else 'PARTIAL — measurements still running; do not treat partial scene averages as final'),
  'All models reuse-on, epoch2000. WideCanvas padding=(0,512) for all SCF models; Mono uses independent eyes batch2, same shared exposure convention.',
  'Per-eye resolution1680x1760. GPU1 training continued throughout; no dual-GPU inference. Telemetry saved per group. These are concurrent-system measurements, not exclusive-host performance.',
  'Identical renderer executable/flags/seeds/cameras per scene. 16 warmup frames (frame14 quality check excluded),80 unprofiled headline frames,16 separately event-profiled frames.',
  'Original=trained frozen eager network + reference online preparation, same checked final writeback. Optimized=shared native/cuDNN/compiled inference primitives + fresh CPU midpoint, fused visibility/geometry and frontend. No retraining, checkpoint conversion or fastMath.',
  'All camera values recomputed every frame; no static-camera cache-hit timing advantage. CPU midpoint is not bit-identical to GPU. Reference source and checkpoints verified before loading.',
  'Quality: live frame14, both eyes, same verified target/cameras;6 HDR repeats. Guard: HDR RMSE degradation<0.5%,PSNR loss<0.01dB,SSIM loss<0.0001. Absolute HDR changes>0.1% remain warnings. This is an optimization parity spot-check, not a replacement for full held-out quality evaluation.',
  'Initial strict original-exposure bitwise check failed on bathroom (1 FP32 ULP, identical FP16 input). Failed logs retained. Existing native exposure uses a different reduction tree. Reviewed frontend gate: exact equality to accepted clean+native Front, original exposure relative difference<1e-6, input max<=0.001 and RMSE<1e-5; end-to-end image quality gates UNCHANGED. Original bitwise failure remains recorded, not relabeled exact.',
  '', 'MAIN SEVEN-SCENE AVERAGES (only complete rows below): ms / stereo frame',
  'model | mode | nscenes | render | online prep | forward | inverse/write | display/copy | bridge/other | real frame | mean scene P95']
 for x in data['averages']:
  lines.append(' | '.join([x['model'],x['mode'],str(x['scenes'])]+[f'{x[k]:.4f}' for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms','other_ms','frame_ms','p95_ms')]))
 lines+=['','PER-SCENE REAL FRAMES','scene | model | mode | prep | forward | real frame | P95']
 for x in rows:lines.append(' | '.join([x['scene'],x['model'],x['mode']]+[f'{x[k]:.4f}' for k in ('prepare_ms','forward_ms','frame_ms','p95_ms')]))
 lines+=['','QUALITY DELTAS: worst per-eye degradation by model; negative differences are improvements','model | nchecks | HDR relative% | PSNR loss dB | SSIM loss | strict HDR warnings']
 for model in sorted({q['model'] for q in data['quality']}):
  qs=[q for q in data['quality'] if q['model']==model];ds=[d for q in qs for d in q['delta']]
  lines.append(f"{model} | {len(qs)} | {max(0.,max(d['hdr_relative'] for d in ds))*100:.6f} | {max(0.,max(-d['psnr_delta'] for d in ds)):.6f} | {max(0.,max(-d['ssim_delta'] for d in ds)):.8f} | {sum(q['strict_hdr_warning'] for q in qs)}")
 frontend=[q['input_max'] for q in data['quality']]
 lines+=['','FRONTEND NUMERICAL DIAGNOSTICS VS ORIGINAL PYTORCH',
  json.dumps({key:max(v.get(key,0.) for v in frontend) for key in ('input','input_rmse','exposure','exposure_relative','exposure_ulps')},indent=2),
  'These are not new architecture changes; the accepted native exposure sum tree is shared by every optimized model. Initial strict-exposure failures remain in live/main/bathroom-* logs; retries use independent directories.']
 lines+=['','Optimized event-stage detail is in event-stages.csv. Inapplicable empty intervals are not real operations. These intervals include CPU dispatch gaps and instrumentation overhead: do not force their sum to equal the separately unprofiled forward total.',
  'P95 column in averages is the arithmetic mean of per-scene P95, not a pooled-tail statistic. Small differences during concurrent GPU1 training may be scheduling variance.',
  'Memory.json includes quality-oracle allocations and must not be labeled inference-only peak memory.',
  'For Mono, network.center_trunk in the CSV denotes two independent deep paths (batch2), NOT a shared central canvas. Mono has no importance/splat/fusion/gather/local-fusion stages. H4 has no separate native_h8/native_h4 interval; H8 has no separate native_h8 interval; non-LocalSkip models have no local-fusion stage.',
  'All pre-existing dirty/untracked files in the initial backup verified unchanged. No GPU1 training pause/resume or scheduler mutation was performed.']
 (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
 print('Wrote',P/'RESULTS.txt')
if __name__=='__main__':main()
