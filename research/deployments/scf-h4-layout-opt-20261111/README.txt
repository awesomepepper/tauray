H4 layout optimization, 2026-11-11

Current scope supersedes the historical list below: see ../PERFORMANCE-SCOPE.txt
and ../performance-scope.json. H4 LS-R is retired from new optimization/tests.
Both current tables contain H1/H2/H4/H4 LS-D/H8/H8 LS-D/H16/H16 LS-D/RT Balanced.
Generate current tables with: python tools/report_active_scf_performance.py
The RESULTS/acceptance files below remain historical three-case evidence.

Scope: H4 / H4 LocalSkip-Direct / H4 LocalSkip-Residual on SM89.
This is a small candidate-validation deployment, not full final acceptance.
The original seven-model deployment and its completed results are preserved.

Changes
  Central joins reuse an exact-copy NHWC kernel instead of the old generic
  compiled upsample+cat path. The trained convolution weights and operators
  are unchanged. Gather tiles pixels and channels together to coalesce NHWC
  input reads and writes the existing NCHW result directly, without a full
  input transpose. It retains the native four-neighbor order, FP32 rounding
  boundaries, coverage gating and FP16 output. FMA contraction is disabled
  in this gather kernel. The native finite-grid/finite-feature contract is
  retained; this is not a general grid_sample replacement.

  Apply after constructing the original H4 adapter and accepted DecoderJoins:
    from stereo_oidn.inference_h4_layout_opt import H4Layout
    layout = H4Layout(adapter)
  The deployment uses the equivalent scf_optimized import namespace.
  Instance-local fallback switches:
    layout.central_enabled = False
    layout.gather_enabled = False
  NCHW center input automatically falls back to the original gather.

Small tests only
  Source tools/rtx4090_env.sh from the repo. Use GPU 0 UUID:
    GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad
  probe.py checks native gather equality on coherent and random/boundary grids,
  fractional/zero masks, zero/noncontiguous coverage, multiple batches and
  channel/pixel tails. It compares joins against interpolate+cat and times
  a small set of full-size launch configurations. Equality compares FP16 bits.

  Live validation (now defaults to H4 and H4 LS-D, kitchen only):
    python research/deployments/scf-h4-layout-opt-20261111/benchmark.py \
      --output ../outputs/scf-h4-layout-opt-20261111/kitchen
  Each live case checks the two central joins and gather against originals on
  identical actual activations. It measures captured stages and four full
  forward variants: previous accepted backend, central-only, gather-only,
  both. Each variant has 8 warmups and 20 samples in alternating order.
  All variants retain the same weights, input, geometry and tuned conv tiles.
  The original HDR/PSNR/SSIM quality gates and 116-frame protocol are retained.

  Both current timing tables must show the active eight SCF models plus RT Balanced.
  Reuse matched kitchen results for models not retested in this iteration,
  explicitly labelling their origin; never mix them with seven-scene means.
  Report, with the matched kitchen references:
    python tools/report_rtx4090_performance.py \
      ../outputs/scf-h4-layout-opt-20261111/kitchen
    python tools/report_active_scf_performance.py

  Raw data: ../outputs/scf-h4-layout-opt-20261111/.
  RESULTS.txt and comparison.json record candidate results, provenance and
  quality limits. Do not describe kitchen results as seven-scene averages.
  Defer the full matrix until the entire optimization effort is ready.
