Quick motion previews, 2026-11-12 (Asia/Shanghai)
Seven existing scenes; original p00 stereo rigs and projections; original reuse-on render settings.
30 static history warmup frames, then 5 cm lateral movement plus 8-degree yaw over 30 frames at 90 Hz pose sampling.
Capture frames 34,38,42,45,48,52,56,60, preserving renderer temporal history. Eight stereo pairs per scene. Original two-frame captures are retained; six additional samples come from replay of the identical deterministic camera/seed sequence.
No high-spp references, no quality metrics, no training, no performance benchmark.
All six models share the same lossless pre-denoising AOVs. Geometry is rebuilt for each current pose.
Use current accepted opt-in inference backends and frozen checkpoint loaders. Default native convolution tiles may differ from tuned performance runs; these images are not timing results.
Each scene uses one fixed exposure derived from the first captured noisy pair. Reinhard followed by sRGB, identical for all methods, all frames and both eyes.
PNG files preserve full image resolution; NPY files preserve FP32 HDR outputs. Overview JPEGs are for navigation only.
Run: source tools/rtx4090_env.sh
python research/deployments/vr-motion-preview-20261112/run.py
Outputs: ../outputs/vr-motion-preview-20261112/index.html
Only GPU0; GPU1 jobs are untouched. Existing completion markers permit resumption.
