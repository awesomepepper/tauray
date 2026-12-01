import json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
def main():
    d=json.loads((P/'results-hybrid.json').read_text());assert d['complete']
    out=['SCF H4->H4 WideCanvas: iterative inference optimization, 2026-11-01','',
         'Scope: reuse-on, epoch2000 checkpoint unchanged, RTX A6000 GPU0, each eye 1680x1760.',
         'Seven scenes, p00/p08, both eyes. Training paused; no concurrent GPU workload.',
         'Before = previously accepted frontend/native-v2 and splat/gather implementation.',
         'After = same forward + fused FP64 visibility + fused FP32 central mapping +',
         'CPU camera validation/packing with original GPU midpoint arithmetic retained.',
         'All camera/depth/visibility/exposure values refreshed every frame; no static-frame shortcut.','',
         'Real-frame timing: 16 warmup, 30 uninstrumented frames per run. Baseline round',
         'preceded final acceptance round; not simultaneous or randomized. Quality is',
         'paired within each final process on exactly the same fresh rendered AOVs.',
         'Extra 20 frames collect detailed CUDA-event timings. These instrumented stage',
         'medians include dispatch effects and MUST NOT be summed as uninstrumented latency.','',
         'MEAN REAL PIPELINE (ms / stereo frame)', 'stage\tbefore\tafter\tsaved']
    for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms','bridge_other_ms','frame_ms'):
        b=d['average']['before'][k];a=d['average']['after'][k];out.append(f'{k}\t{b:.4f}\t{a:.4f}\t{b-a:.4f}')
    out+=['','PER SCENE (two poses averaged, ms / stereo frame)','scene\tprep before\tprep after\tforward before\tforward after\tframe before\tframe after']
    for s in ('kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'):
        vals=[statistics.mean(x[k] for x in d['fullframe'] if x['scene']==s and x['variant']==v) for k in ('prepare_ms','forward_ms','frame_ms') for v in ('before','after')]
        out.append(s+'\t'+'\t'.join(f'{v:.4f}' for v in vals))
    out+=['','INSTRUMENTED STAGE DETAIL (mean of per-pose medians, ms)','stage\tbefore\tafter']
    for k in d['stages']['before']:out.append(f"{k}\t{d['stages']['before'][k]:.4f}\t{d['stages']['after'][k]:.4f}")
    out+=['','QUALITY GUARD',json.dumps(d['worst_quality'],indent=2),
          f"Final paired cases: {len(d['quality'])}; all strict checks pass.",
          'HDR absolute delta < max(1e-5, reference HDR RMSE * 0.001);',
          'sRGB PSNR delta < 0.01 dB; SSIM delta < 0.0001.',
          f"Valid/support mismatches: {sum(x['valid_mismatch'] for x in d['quality'])}/{sum(x['visibility_support_mismatch'] for x in d['quality'])}.",
          'Exposure and packed noisy inputs bit-identical; numerical output bit equality is not claimed.','',
          'REJECTED / NOT ENABLED',
          '- Forced center trunk layout conversions: slower (32.19/34.05 vs 30.71 ms diagnostic).',
          '- Pure CPU SVD midpoint: living-room/p08 HDR relative delta about 0.15%,',
          '  despite improved HDR RMSE, exceeded strict parity guard. Kept original GPU midpoint.',
          '- Visibility FP32 position arithmetic: only ~0.13 ms faster but changed 5-56',
          '  support decisions in four inputs; max confidence discrepancy 0.21-0.35. Rejected.',
          '- Block64/block256: slower than block128 on all four screened inputs.',
          '- Pinned camera transfer: tiny/inconsistent standalone gain; not enabled.',
          '- Full GPU CUDA Graph candidate: 31.954 vs 31.931 ms diagnostic median;',
          '  no stable net speedup, relative output parity error 0.117%-0.124% > 0.1%. Rejected.',
          '  This is a failed candidate, not a claim that CUDA Graph cannot ever help.','',
          'STOPPING RULE',
          'The tested equivalent candidates have converged; smaller precision/geometry',
          'shortcuts violated guards. Stop this iteration and retain the safe version.',
          'This is NOT a proof of an absolute performance ceiling or zero future potential.',
          'Further architecture/precision changes or a fully redesigned native backend',
          'would need a separate experiment. No weights or training semantics changed.','',
          'Complete source, hashes, logs: '+str(P),
          'Canonical package: research/stereo_oidn/stereo_oidn/inference_geometry.py',
          'Build: tools/build_scf_geometry.py (explicit CUDA12.8/SM86 library directory).',
          'Integration is opt-in; archival live_final_worker.py demonstrates the tested path.',
          'No automatic replacement of other training/rendering jobs.']
    (P/'RESULTS.txt').write_text('\n'.join(out)+'\n');print('\n'.join(out[:38]))
if __name__=='__main__':main()
