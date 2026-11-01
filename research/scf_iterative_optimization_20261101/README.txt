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
Final acceptance requires paired fresh live AOV quality against matched
reference-camera identities, seven scenes x two poses, both eyes. Real frame
latency is independently measured with 16 warmup + 30 uninstrumented frames,
followed by 20 CUDA-event stage frames. No rendering/performance workers run
concurrently. The full multi-scene suite was still running at this checkpoint.

Actual toolkit: CUDA 12.8, RTX A6000 SM86; no fastMath/FMA contraction in custom
kernels. FP64 geometric positions are retained; numerical bit equality is
not claimed. Existing train/model modifications are NOT part of these commits.
