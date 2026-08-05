# ReSTIR native / WSKP 四组对照实验

## 目标

实验比较四个配置：

1. `independent ReSTIR native`；
2. `stereo ReSTIR PT v2.1 native`；
3. `independent ReSTIR WSKP denoised`；
4. `stereo ReSTIR PT v2.1 WSKP denoised`。

其中 native/WSKP 对使用完全相同的 ReSTIR preset、随机种子、双目相机、
分辨率、warmup 和测量帧数。Stereo v2.1 的 WSKP pass 位于跨眼 reservoir
融合之后；因此 native 与 WSKP 的差异只包含 WSKP 后处理及其所需同步。

## 推荐配置

- Release build，关闭 Vulkan validation；
- 每眼 1280x720，IPD 0.064，recenter distance 1；
- 16 帧 warmup，之后测量 50 帧；
- 每种方法固定同一 `rng-seed`；
- 参考图使用同一双目 camera grid、同一 filmic tonemap，每眼独立渲染
  16384 spp；
- 默认依次运行两个匹配场景：`Sponza + sponza.wskp` 与
  `living-room + livingroom.wskp`。

默认的一键实验：

```powershell
.\run_restir_wskp_experiment.ps1 `
  -Configuration Release `
  -Width 1280 -Height 720 `
  -WarmupFrames 16 -FrameCount 50 `
  -ReferenceSpp 16384
```

只重新分析已有输出：

```powershell
.\run_restir_wskp_experiment.ps1 `
  -SceneName Sponza,living-room -WskpModel auto `
  -WarmupFrames 16 -AnalyzeOnly
```

也可以分别执行三个阶段：

```powershell
.\render_native_results.ps1 -SceneName Sponza -GroundTruth
.\render_native_results.ps1 -SceneName Sponza -Method comparison
.\render_wskp_results.ps1 -SceneName Sponza `
  -WskpModel sponza -Renderer comparison
py -3 .\tools\analyze_restir_wskp_results.py `
  --scene Sponza --wskp-model sponza
```

## 输出和指标定义

四组图像和计时分别位于：

- `result/native-undenoised/<scene>/restir/`；
- `result/native-undenoised/<scene>/stereo-restir-v2.1-reuse-on/`；
- `result/wskp-denoised/<scene>/<model>/restir/`；
- `result/wskp-denoised/<scene>/<model>/stereo-restir-v2.1-reuse-on/`。

双目参考图位于 `reference/stereo/<scene>/eye_0.png` 和 `eye_1.png`。
统计结果位于 `result/restir-wskp-metrics/<scene>/<model>/`：

- `metrics.csv` / `metrics.json`：四组汇总指标和成对差值；
- `timing_frames.csv`：warmup 后每帧 GPU、HOST 和 WSKP 时间；
- `psnr_frames.csv`：逐帧、逐眼 MSE 与 PSNR；
- `report.md`：可直接引用的汇总表。

性能主指标是 timing log 中 warmup 后 `DEVICE` total 的均值和 p95；在多 GPU
日志中取各设备的最大值，因为它决定帧的关键路径。`1000 / GPU mean ms` 是每秒
完成的双目帧对数。WSKP 时间是同帧所有 `[wskp (... viewports)]` stage 之和。

质量主指标是将所有测量帧和双眼 RGB 像素的 MSE 汇总后再换算的 pooled PSNR：

```text
PSNR = 10 log10(255^2 / mean(MSE_RGB8))
```

报告还给出最后一半帧的 steady-state PSNR 和最后一帧的双眼 pooled PSNR。
由于两个渲染脚本输出 PNG，当前指标属于 8-bit、filmic-tonemapped display-space
PSNR；它适合评价交付图像，但不能替代 linear-HDR PSNR。

## 解释约束

ReSTIR 原生 G-buffer 已占满硬件支持的 raster MRT。WSKP 在 ReSTIR 路径中因此
复用已有 depth、normal、motion 和 albedo，并由最终 radiance/albedo 得到 diffuse
irradiance 近似；无法由 diffuse 项解释的能量作为未滤波 residual 保留。这个适配
不会修改 native reservoir 或 v2.1 的跨眼融合，但结果应表述为“WSKP 的 ReSTIR
适配效果”，不能外推成 WSKP 在其原始训练 renderer 上的普遍结论。

单次 50 帧运行适合工程回归。若用于论文或显著性结论，应至少使用 5 个独立 seed，
随机化四个方法的运行次序，报告 seed 间 bootstrap 95% CI，并在多个与模型匹配的
场景上重复实验。
