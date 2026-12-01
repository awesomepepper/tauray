H16 profiling and optimization, 2026-11-11

Scope: H1, H2, H4, H8, H16, RT Balanced are the active performance roster.
This experiment changes H16 only. H4 LS-R remains retired; LS-D models are
paused for performance work. Preserve their checkpoints and historical data.

Evidence and limits
  Output directory: ../outputs/scf-h16-nsight-20261111/ relative to repo.
  ncu-permission.log records the actual ERR_NVGPUCTRPERM failure.
  Driver RmProfilingAdminOnly=1; current account lacks counter access.
  Nsight Compute 2025.1 is installed, but no hardware-counter measurements
  were obtained. Do NOT claim measured DRAM utilization, cache hit rates,
  achieved occupancy, warp stall reasons, or that all stages reach a ceiling.
  Nsight Systems 2024.6 worked: h16-{baseline,optimized,final}.nsys-rep,
  matching SQLite exports and *.analysis.json retain CUDA/NVTX timings,
  registers/thread, block dimensions, shared memory and local-memory sizes.
  Each profile captures three warmed replay frames, preserving actual live
  input tensor strides, camera data and selected baseline convolution tiles.
  Replay is not the whole rendered-frame benchmark and is labelled separately.
  No rendering shader performance counters were captured either.

Validated changes
  inference_h16_layout_opt.H16Layouts retains NHWC pool1/2/3 skips and only
  converts pool4 to NCHW for the existing routing consumer. It removes the
  duplicate pool1 NCHW buffer and pool2/3 layout round trips. All five encoder
  outputs are bitwise equal on the live validation input; shape/stride evidence
  is in candidate-checks.json and replay-layouts*.json.
  inference_h16_tail_opt.H16TailBackend selects cuDNN only for full-resolution
  64->32 and 32->8 tail convolutions. The other seven native convolution
  shapes showed no win in the same-input microbenchmark and remain unchanged.
  Actual cuDNN kernel names contain f16f16_f16f32_f32; FP32 accumulation remains.
  The final kernel fuses half-precision bias, RGB selection and NHWC->NCHW
  output. It matches the preceding cuDNN bias+copy implementation bitwise on
  the actual input. Convolution backend changes as a whole are not bitwise.
  Switch SCF_H16_OPT=0 to use the accepted baseline; =1 selects the candidate.
  Changes are per-instance and do not modify training or checkpoint values.

Small validation only
  baseline/: one kitchen case and a frame14 snapshot, unchanged backend.
  optimized/: first candidate (NHWC skips + two cuDNN layers).
  final/: final candidate (also fused bias/RGB output).
  These are sequential development checks, not a multi-model/scene matrix.
  Each uses the established 116-frame protocol and original HDR/PSNR/SSIM
  guards. Other model results are reused; no training or full acceptance run.
  Final same-input alternating A/B: baseline 16.997374 ms, candidate 16.036189 ms
  (8 warmup, 20 samples each; no profiler). About 5.65% lower forward latency.
  Current live runs: forward 18.831538 -> 18.146329 ms; frame 69.653781 ->
  69.186564 ms. Do not attribute all between-run timing variation to the code.
  The first candidate's live frame was faster than the final candidate's live
  frame, while paired forward and CUPTI both improve; retain all measurements,
  do not select the fastest run or present it as deterministic frame savings.
  Final original-network quality guard passed. Native-baseline versus final
  output RMSE=8.458034e-5, max=0.00048828125. Encoder and bias/layout checks
  passed exactly. Still only single-scene validation, not full-scene acceptance.

Reproduce from repo after source tools/rtx4090_env.sh
  SCF_H16_OPT=1 python research/deployments/scf-h16-nsight-20261111/benchmark.py --output <fresh-output-directory>
  python tools/report_rtx4090_performance.py <fresh-output-directory>
  python3 tools/report_active_scf_performance.py
  Existing output directories must not be overwritten.

Nsight Systems (use a fresh report path and an idle GPU0):
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,cudnn --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-memory-usage=true --output=<fresh-report> env CUDA_VISIBLE_DEVICES=GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad SCF_BENCH_MODEL=scf-h16-on SCF_H16_OPT=1 H16_PROFILE_TAG=repeat python research/deployments/scf-h16-nsight-20261111/probe.py --profile
  nsys export --type sqlite --output <fresh-report>.sqlite <fresh-report>.nsys-rep
  python3 research/deployments/scf-h16-nsight-20261111/analyze_nsys.py <fresh-report>.sqlite

Once an administrator enables counter access, a bounded follow-up is:
  ncu --profile-from-start off --launch-count 80 --clock-control none --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section SchedulerStats --section WarpStateStats --export <fresh-ncu-report> env CUDA_VISIBLE_DEVICES=GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad SCF_BENCH_MODEL=scf-h16-on SCF_H16_OPT=1 H16_PROFILE_TAG=ncu python research/deployments/scf-h16-nsight-20261111/probe.py --profile
  Collect a few selected expensive kernels first if replay cost is excessive.
  Do not infer permission from ncu --version; it failed on actual GPU sampling.
  No driver/module reload or change affecting GPU1 was performed.

References
  https://developer.nvidia.com/ERR_NVGPUCTRPERM
  https://docs.nvidia.com/nsight-compute/ProfilingGuide/
  https://docs.nvidia.com/cuda/ada-tuning-guide/
  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
