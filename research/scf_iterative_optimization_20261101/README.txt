Iterative SCF H4-return WideCanvas inference optimization, 2026-11-01.

These are archival server experiment scripts, not portable stand-alone tools.
Authoritative executable workspace: /data2/syq/stereo-oidn-iterative-opt-20261101
They depend on previously frozen benchmark/model/data adapters. Do not run
against occupied GPUs or bypass the checkpoint-boundary pause checks.

Baseline: accepted routing kernels plus frontend/native-v2 decoder; no new
network architecture or weights. Only the new prep path changes camera,
visibility and central projection implementation. All source tensors are
fresh every frame. No static-camera/frame reuse benchmark shortcut.

Round 1: forced trunk layout conversions were slower; rejected.
Round 2: CPU per-frame camera validation/SVD plus batched constant transfer.
Round 3: fused confidence with original 4-neighbor surface checks (v1).
Round 4: guarded analytic footprint, then block-shared camera derivatives,
         then FP64 reciprocal/affine-position specialization (v2/v3/v4).
         General camera matrices use the original FP64 path.
Round 5: explicit fused central geometry kernel vs eager/compiled geometry.

Initial fixture comparisons are diagnostic parity, not final scene quality.
Final acceptance uses paired fresh live AOV quality against matched
reference-camera identities, seven scenes x two poses, both eyes. Real frame
latency is independently measured with 16 warmup + 30 uninstrumented frames,
followed by 20 CUDA-event stage frames. No rendering/performance workers run
concurrently. The final hybrid-camera multi-scene suite has now passed, along
with the actual CUDA camera/dynamic-update unit tests (8 passed, no skips).

Actual toolkit: CUDA 12.8, RTX A6000 SM86; no fastMath/FMA contraction in custom
kernels. FP64 geometric positions are retained; numerical bit equality is
not claimed. Existing train/model modifications are NOT part of these commits.

FINAL SELECTION
See RESULTS.txt and results-hybrid.json. CPU camera validation/packing is kept,
but the default retains the original GPU midpoint SVD/inverse arithmetic. The
pure CPU midpoint candidate failed a strict HDR parity check on living-room/p08
and is NOT selected, despite slightly improving its HDR RMSE. All 14 final
scene/pose comparisons pass the unchanged strict metric guards; masks agree.

Online prep: 10.0712 -> 4.7315 ms; actual live full frame: 159.6327 -> 154.2833 ms.
The previous accepted routing/native frontend is the baseline, so this report
does not double-count the earlier splat/gather speedups. Forward is unchanged;
its small timing difference is not credited as a new forward optimization.

Block size changes, FP32 surface positions, pinned upload and full CUDA Graph
were screened. See rejection evidence rather than enabling them automatically.
This iteration has converged among the tested safe candidates, NOT established
an absolute performance ceiling. Future backend/architecture work may still help.

Canonical opt-in implementation: stereo_oidn/inference_geometry.py and
native_inference/{geometry,visibility}.cu; build with tools/build_scf_geometry.py.
Tested live integration: live_final_worker.py using explicit built libraries.
Final source/library hashes: acceptance-audit.json. No frozen training code or
model checkpoint was changed. Training restore is recorded separately.
