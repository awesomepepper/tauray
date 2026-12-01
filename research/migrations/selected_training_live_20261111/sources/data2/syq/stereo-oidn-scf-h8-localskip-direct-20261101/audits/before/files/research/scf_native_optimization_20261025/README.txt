SCF H4->H4 WideCanvas reuse-on: OIDN-inspired inference optimization

Selected backend: aligned+encode. Mean forward time over six stereo inputs:
54.2306 -> 45.7933 ms (15.56% less time) on one RTX A6000, FP16.
These are network-only times, not renderer/online-preparation/frame latency.
This is a PyTorch/cuDNN implementation, NOT a native OIDN RT API model.

Accepted changes:
- Prepacked immutable convolution weights and explicit channel-last regions.
- Encoder conv+bias+ReLU fusion using cuDNN (verified in profiler).
- Decoder input zero-padding from 73 to 80 channels for aligned convolution.
- Decoder preserves FP16 conv-output rounding BEFORE adding bias/ReLU.
- The selected decoder still materializes concat. No trained parameters changed.
Center trunk, splat/gather, geometry, H2 decoder and exposure/PU rules stay unchanged.

Rejected candidates are retained for reproducibility, NOT enabled by default:
- Split-concat plus tail fusion: ~44.69 ms, but failed HDR tolerance on 4/6 cases.
- Additional outer-block fusion: ~40.39 ms, also failed on 4/6 cases.
- Fused central trunk: random-feature test exceeded pointwise tolerance.
- Aligned tail plus fused H2 changed layout and slowed the decoder in the tested case.
No fastMath/reduced-accumulator mode was used to obtain the accepted speedup.

Validation: kitchen, bathroom, living-room x p00/p08, both eyes checked separately;
same epoch-2000 checkpoint, 40 timed runs after 10 warmups per path/case.
Per-eye tolerances: |PSNR delta| <0.01 dB, |SSIM delta| <0.0001,
|HDR RMSE delta| < max(1e-5, reference HDR RMSE * 0.001).
Maximum accepted per-eye changes: 0.002714 dB, 0.000001550 SSIM,
0.00008523 HDR RMSE; max relative HDR RMSE change 0.06757%.
CUDA Graph is supplementary: one kitchen input, 45.30 ms replay / 45.66 ms
including copies from already prepared GPU input/geometry buffers. Not a six-case
or renderer benchmark. Dynamic input/geometry updates were explicitly checked.

Reusable implementation:
research/stereo_oidn/stereo_oidn/inference_aligned_tail.py
research/stereo_oidn/stereo_oidn/inference_blocks.py
The inference_tail.py module contains experimental rejected tail-fusion variants.

With a NEW instance of the previously validated H4-return Staged adapter:
    from stereo_oidn.inference_aligned_tail import configure_h4_inference
    optimized = configure_h4_inference(adapter, fuse_encoder=True)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        result = optimized(inputs, geometry)
Load the exact checkpoint, move to CUDA FP16 and call eval BEFORE configuring.
Warm up each shape outside timing. Weights are copied once, so rebuild the adapter
after loading/changing weights. Not for training. Revalidate other checkpoints,
resolutions and devices. Existing renderer/training paths are NOT globally changed.

Experiment scripts here are a source archive, NOT ready-to-run local jobs.
They depend on absolute server paths for the preceding staged adapter, frozen
model code, official weights, datasets, geometry, metrics and Python environment.
Review/remap these paths and GPU UUIDs before execution. training_control.py is
historical server job-control code; do not run it unchanged on another machine.
Data, checkpoints, logs, generated compiler caches and active scheduler state are
excluded. Full raw measurements/profile are under the original source_root.
source-inventory.json records original and archived hashes, including newline
normalization. CPU safety/model regression tests: 37 passed (no GPU use).
