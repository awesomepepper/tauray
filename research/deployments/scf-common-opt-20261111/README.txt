SCF common inference optimization, RTX 4090 / SM89, 2026-11-11

Current scope supersedes the historical list below: see ../PERFORMANCE-SCOPE.txt
and ../performance-scope.json. H4 LS-R is retired; H1 and H2 are now in scope
through their dedicated compatible launchers. Current nine-column tables:
  python tools/report_active_scf_performance.py
This directory preserves the previous seven-model acceptance evidence.

Scope
  H4, H4 LocalSkip-Direct, H4 LocalSkip-Residual, H8, H8 LocalSkip-Direct,
  H16, H16 LocalSkip-Direct; the existing reuse-on weights and renderer.
  No training, checkpoint conversion, precision change or quality relaxation.

Implementation
  stereo_oidn.inference_join_opt.DecoderJoins(adapter) installs the new decoder
  joins on that adapter instance. It retains the reference implementation:
      joins = DecoderJoins(adapter)
      joins.enabled = False  # immediate reference fallback
  For the existing deployment import namespace, use scf_optimized instead of
  stereo_oidn. Apply after constructing the H4/H8/H16 inference adapter.

  The H1 NHWC join uses adjacent flat stores. H2 with NCHW skips uses larger
  pixel/channel tiles. H4 and H8 have their own measured launch policies.
  Unrecognized shapes use the original implementation. Loads respect actual
  strides, including the nine-channel view into the padded input; zero padding
  and signed activations retain their existing semantics. The original source
  and baseline deployment defaults are kept as the reproducible reference.

  In this deployment's benchmark, SCF_COMMON_OPT=1 (default) enables the new
  joins, and SCF_COMMON_OPT=0 disables them. No global module monkeypatching.

Validation and measurement
  Source tools/rtx4090_env.sh from the repo before running the commands below.
  Use the migration environment's python and GPU 0 UUID:
    GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad
  check_join.py checks 24 full-sized/boundary/stride/padding cases, including
  signed zero, against both the old kernel and interpolate+cat using FP16 bits.
  Each live case checks every new join against the original on its actual
  activations. It then alternates baseline/new complete forward on exactly
  the same prepared input, geometry, weights and selected convolution tiles:
  8 warmup + 20 timed samples per variant, CUDA events, no profiler.
  Existing original-network HDR/PSNR/SSIM quality gates remain mandatory.

  Iteration policy (user instruction): use small, quick kernel/representative
  model tests while developing optimizations. Run the full seven-model,
  seven-scene matrix only once the optimization work is ready for final
  acceptance. Both timing tables must always include RT Balanced, with its
  measurement provenance. Existing RT baseline may be reused and labelled.

  By default benchmark.py selects kitchen and H4/H8/H16 only. Explicit
  --models and --scenes narrow or customize the quick test further.

  At final acceptance only, run the seven-scene online matrix:
    python research/deployments/scf-common-opt-20261111/benchmark.py \
      --full-matrix \
      --output ../outputs/scf-common-opt-20261111/optimized \
      --models scf-h4-on scf-h4-local-direct-on scf-h4-local-residual-on \
        scf-h8-on scf-h8-local-direct-on scf-h16-on scf-h16-local-direct-on

  This reuses the original renderer commands, GPU lock, 116-frame protocol,
  warmup, unprofiled headline window, CUDA event window and CUPTI window.
  Paired A/B and quality checks happen before the headline timing window.
  Original convolution tuning is retained; paired variants share its choices.

  Summarize after completion:
    python tools/report_rtx4090_performance.py \
      ../outputs/scf-common-opt-20261111/optimized
    python research/deployments/scf-common-opt-20261111/report_results.py

Evidence
  Outputs live outside the repo at ../outputs/scf-common-opt-20261111/.
  join-validation.json: bit-pattern tests.
  join-probe.json: initial all-NHWC synthetic measurements.
  join-strides-probe.json and join-h2-mixed-probe.json: actual layout policies.
  optimized/: raw live data, identity hashes, quality, tuning, traces and tables.
  comparison.json: audited per-scene paired A/B and aggregate measurements.
  The Chinese .txt report prints full-frame and network-functional tables.

Rejected experiments
  The initial flat-512 policy for all large joins passed correctness but made
  real H4 slower: its H2 NCHW loads were poorly coalesced. Retained under
  rejected-flat-all-layouts/ for traceability. This exposed why full-sized
  all-NHWC synthetic measurements alone are insufficient.
  build_vector8.py and probe_vector8.py test only the CUTLASS epilogue vector
  width 4 -> 8, keeping FP32 accumulation. All 27 shape/tile comparisons were
  exact, but the nine selected convolutions had no meaningful aggregate gain.
  This library is deliberately not selected by the accepted deployment.

Interpretation
  Use paired A/B to attribute network gains. Historical whole-frame results
  have the same settings and bitwise input/camera identity but were measured
  at another time. CUPTI activity durations are independent profiling samples;
  they must not be summed or subtracted as if they were unprofiled latency.
  H4/H8/H16 central trunks cover different resolutions and are not equivalent
  workloads. The reference RT Balanced also uses a different accumulator mode.
