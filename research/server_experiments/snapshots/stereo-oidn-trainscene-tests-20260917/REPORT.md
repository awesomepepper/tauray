# 训练场景上的独立新噪声 / 新姿态质量测试

状态：全部完成。原训练数据和 checkpoint 未修改。

PA/C 固定使用第 40 轮 last；不按本次测试选模。Official-RT 为 OIDN 2.5.1 原生 CUDA High/HDR/cleanAux、内置权重及默认自动缩放；Official-Weights 为未训练 Mono + 同一官方 Balanced TZA。

原姿态新噪声：4 场景 × 16 姿态 × 4 新种子 × reuse off/on =512 组；仅复用完全匹配姿态的 reference。新姿态新噪声：4 场景 × 8 未训练姿态 × 4 新种子 × reuse off/on =256 组，重新生成 reference 并通过独立双种子收敛检查。每眼 1680×1760，预热16帧，采集第17帧，每个 noisy 从新进程/新 ReSTIR 历史开始。

以下为四场景等权均值；HDR PSNR 的逐样本峰值=max(1,max(abs(reference)))，RMSE 为逐样本 RMSE 的均值；PU2 MS-SSIM 为项目 7×7 五尺度实现；双目误差为 stereo-safe 对应点上的左右眼残差 L1。高亮依 reference 亮度99分位数，包含并列值；详细比例在逐状态记录。

| 测试 | reuse | 方法 | HDR RMSE ↓ | HDR PSNR dB ↑ | PU2 MS-SSIM ↑ | 双目残差 L1 ↓ |
|---|---|---|---:|---:|---:|---:|
| newnoise | off | Noisy | 0.230863 | 39.207 | 0.956634 | 0.064761 |
| newnoise | off | Official-RT | 0.216340 | 44.642 | 0.995586 | 0.020401 |
| newnoise | off | Official-Weights | 0.260546 | 43.657 | 0.995045 | 0.022990 |
| newnoise | off | PA | 0.179638 | 44.469 | 0.997239 | 0.015504 |
| newnoise | off | C | 0.248796 | 41.210 | 0.996334 | 0.018832 |
| newnoise | on | Noisy | 0.211222 | 40.030 | 0.961926 | 0.038864 |
| newnoise | on | Official-RT | 0.207839 | 44.961 | 0.995716 | 0.018844 |
| newnoise | on | Official-Weights | 0.253873 | 43.883 | 0.995192 | 0.021225 |
| newnoise | on | PA | 0.175362 | 44.796 | 0.997383 | 0.013419 |
| newnoise | on | C | 0.245871 | 41.438 | 0.996607 | 0.016424 |
| newnoise | all | Noisy | 0.221042 | 39.618 | 0.959280 | 0.051812 |
| newnoise | all | Official-RT | 0.212089 | 44.801 | 0.995651 | 0.019622 |
| newnoise | all | Official-Weights | 0.257209 | 43.770 | 0.995119 | 0.022107 |
| newnoise | all | PA | 0.177500 | 44.632 | 0.997311 | 0.014462 |
| newnoise | all | C | 0.247333 | 41.324 | 0.996471 | 0.017628 |
| newpose | off | Noisy | 0.230712 | 39.185 | 0.956632 | 0.064662 |
| newpose | off | Official-RT | 0.214784 | 44.676 | 0.995591 | 0.020267 |
| newpose | off | Official-Weights | 0.258530 | 43.707 | 0.995049 | 0.022741 |
| newpose | off | PA | 0.178578 | 44.464 | 0.997251 | 0.015462 |
| newpose | off | C | 0.247788 | 41.191 | 0.996345 | 0.018763 |
| newpose | on | Noisy | 0.211170 | 40.002 | 0.961934 | 0.038841 |
| newpose | on | Official-RT | 0.206614 | 44.994 | 0.995722 | 0.018711 |
| newpose | on | Official-Weights | 0.251990 | 43.935 | 0.995197 | 0.020971 |
| newpose | on | PA | 0.174300 | 44.793 | 0.997396 | 0.013377 |
| newpose | on | C | 0.244904 | 41.418 | 0.996619 | 0.016344 |
| newpose | all | Noisy | 0.220941 | 39.594 | 0.959283 | 0.051751 |
| newpose | all | Official-RT | 0.210699 | 44.835 | 0.995657 | 0.019489 |
| newpose | all | Official-Weights | 0.255260 | 43.821 | 0.995123 | 0.021856 |
| newpose | all | PA | 0.176439 | 44.628 | 0.997324 | 0.014419 |
| newpose | all | C | 0.246346 | 41.305 | 0.996482 | 0.017553 |

这是已见场景的新噪声/局部新视角测试，不能替代未见场景泛化测试。原训练噪声种子与本次种子互斥，姿态规划和哈希在 plan.json。没有为了降低测试损失修改曝光或 reference。

每状态 RAW、NPZ 验证及质量结果分别保存在两个数据盘测试目录；原有训练数据保持不动。
