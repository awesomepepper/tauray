H1 native inference optimization — kitchen quick validation

The opt-in experiment preserves the original checkpoint, full-resolution live
geometry, FP32 accumulation, and original quality gates. It replaces the network
adapter with native encode/splat, compiled symmetric fusion, central decoder
joins, fused central nearest-upsample plus bilinear gather, and a batched native
tail. The original H1 adapter remains available.

Run from repository root after sourcing tools/rtx4090_env.sh:
../environment/rtx4090/bin/python research/deployments/scf-h1-native-opt-20261111/benchmark.py --output ../outputs/scf-h1-native-opt-20261111/kitchen
Use a fresh output directory for any future run; current measurements are retained.

Only one kitchen case was tested: 1680 x 1760 per eye, reuse on, RTX4090.
The existing 116-frame protocol retains 80 non-profiling headline samples,
16 stage-event samples, and 4 separate CUPTI samples after 16 warmup frames.
Original-versus-native same-input forward check: 8 warmup plus 20 samples.
Original 156.673939 ms -> native 61.337491 ms. The worker retains its legacy
JSON key staged_nchw for the candidate; this is not the backend layout.
Live headline forward: 61.046293 ms; whole frame: 120.898163 ms;
prepare + forward + post: 73.158285 ms. Preparation remains unoptimized.

Original quality guard passed. Worst absolute PSNR delta < 0.001 dB,
SSIM delta < 1.2e-6. These are numerical, not bitwise-equivalence results.
Fused gather full-resolution check: RMSE 1.892478e-6, max error 0.001953125;
small gather and tail concat checks are exact. See check.py and acceptance.json.
Candidate source hashes match measured metadata. The nine-model report verifies
identical inputs, cameras, renderer, GPU and timing protocol across columns.
There is one unscoped 8-byte HtoD copy per CUPTI sample (0.000352 ms), caused
by scalar setup between encode and importance; it remains explicit in reports.
No unassigned GPU kernels are accepted by the active report audit.

Results and traces: ../outputs/scf-h1-native-opt-20261111/ (relative to repo).
Current nine-model report: python3 tools/report_active_scf_performance.py
All other columns reuse earlier matching kitchen results. No full matrix,
training, precision reduction or checkpoint change was performed.
