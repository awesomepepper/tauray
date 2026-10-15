# PA / C 与两个官方 OIDN 基线：本轮最终评测

两项正式训练各完成 40 轮。PA：2026-09-17 00:38:04 UTC；C：02:34:35 UTC。主结果使用验证集选出的 best，不使用测试集重新选模。
PA best 为第 1 轮；C best 为第 13 轮。

## 结论

本轮 best PA/C 在两个 reuse 输入域以及三个测试场景上，平均 HDR PSNR 和 PU2 MS-SSIM 均未超过 Official-Weights 或 Official-RT。训练完成并不等于达到了替换官方模型的质量门槛。
PA/C 虽然比 noisy 输入有更高的结构指标，但整体 HDR RMSE 更大；质量评价不能仅看平滑程度或 SSIM。此结论针对当前 best checkpoint 和当前测试集，不代表所有训练策略或优化部署后的架构极限。

## 范围与定义

- 测试场景 bathroom2、kitchen、living-room，各 16 个姿态、两个种子、reuse-on/off，共 192 组双目、384 张单眼图；每眼 1680×1760。没有重新训练、改划分或改 reference。
- Official-RT：OIDN 2.5.1 原生 CUDA RT，High、HDR、cleanAux、srgb=false、内置官方权重，inputScale 使用默认自动计算。两眼独立滤波，顺序执行。
- Official-Weights：未训练的项目 Mono，载入官方 Balanced rt_hdr_calb_cnrm.tza，沿用项目 PU2 预处理和线性 HDR 解码。
- PA/C/Official-Weights：正式训练冻结代码的 PyTorch FP32 eager 实现，AMP/TF32 关闭。Official-RT 为官方优化后端及内部精度；它与 Official-Weights 的权重、曝光处理和执行后端不同，不预设数值相等。
- 原始数据为修正后 Stereo ReSTIR PT v2.1 输入；off 仅关闭跨眼复用，时间/空间复用仍开启。这里不把 off 当成普通 PT，也不冒充重新训练 on/off 四格矩阵。
- PSNR：线性 HDR，逐双目样本峰值 max(1,max(abs(reference)))；RMSE 为逐样本 RMSE 的均值，不是先合并所有像素再开方。先对每场景求均值，再等权平均三个场景。
- MS-SSIM：PU2 编码后截到 [0,1]，项目局部 7×7、五尺度实现，并非标准 11×11 实现。另报不裁剪线性 HDR 的 RMSE/PSNR，避免仅由结构指标判断质量。
- 双目误差：有效且 stereo-safe 对应点上的左右眼残差 L1，越低越好。
- 每个样本所读取的 NPZ 档案经过 SHA256 校验；模型/数据清单/权重/源码身份保存在 plan.json，checkpoint 为本目录快照。

## 完整测试集质量

| reuse | 方法 | 平均 HDR RMSE ↓ | 平均 HDR PSNR dB ↑ | PU2 MS-SSIM ↑ | 双目残差 L1 ↓ |
|---|---|---:|---:|---:|---:|
| off | Noisy | 0.351091 | 42.304 | 0.946398 | 0.119397 |
| off | Official-RT | 0.273658 | 45.474 | 0.996267 | 0.017993 |
| off | Official-Weights | 0.293448 | 44.556 | 0.995968 | 0.018947 |
| off | PA | 0.434366 | 41.519 | 0.994828 | 0.021782 |
| off | C | 0.408848 | 41.784 | 0.993564 | 0.025421 |
| on | Noisy | 0.333227 | 42.903 | 0.954269 | 0.070432 |
| on | Official-RT | 0.269742 | 45.738 | 0.996422 | 0.015980 |
| on | Official-Weights | 0.291332 | 44.669 | 0.996141 | 0.016646 |
| on | PA | 0.432519 | 41.582 | 0.995262 | 0.018188 |
| on | C | 0.404045 | 41.872 | 0.994300 | 0.020301 |
| all | Noisy | 0.342159 | 42.604 | 0.950334 | 0.094915 |
| all | Official-RT | 0.271700 | 45.606 | 0.996345 | 0.016987 |
| all | Official-Weights | 0.292390 | 44.612 | 0.996055 | 0.017796 |
| all | PA | 0.433442 | 41.551 | 0.995045 | 0.019985 |
| all | C | 0.406447 | 41.828 | 0.993932 | 0.022861 |

## 按场景：on/off 合并

| 场景 | 方法 | HDR RMSE ↓ | HDR PSNR dB ↑ | PU2 MS-SSIM ↑ |
|---|---|---:|---:|---:|
| bathroom2 | Noisy | 0.661303 | 45.563 | 0.971444 |
| bathroom2 | Official-RT | 0.581557 | 46.681 | 0.998092 |
| bathroom2 | Official-Weights | 0.607303 | 46.303 | 0.997977 |
| bathroom2 | PA | 0.931722 | 42.576 | 0.997444 |
| bathroom2 | C | 0.850144 | 43.377 | 0.996653 |
| kitchen | Noisy | 0.177742 | 39.148 | 0.960822 |
| kitchen | Official-RT | 0.130883 | 41.808 | 0.997626 |
| kitchen | Official-Weights | 0.143510 | 41.008 | 0.997416 |
| kitchen | PA | 0.179316 | 39.073 | 0.996861 |
| kitchen | C | 0.200414 | 38.106 | 0.996263 |
| living-room | Noisy | 0.187432 | 43.099 | 0.918735 |
| living-room | Official-RT | 0.102659 | 48.329 | 0.993317 |
| living-room | Official-Weights | 0.126357 | 46.525 | 0.992771 |
| living-room | PA | 0.189289 | 43.003 | 0.990831 |
| living-room | C | 0.168782 | 44.001 | 0.988879 |

## 性能

RTX A6000 物理 GPU1，每次仅一个方法进程；每组处理完整双目输入。选取三个测试场景 p00/p08、seed330001、reuse-on/off 共 12 组，每组预热 5 次、正式 20 次，汇总 240 次。
Resident：输入已在 GPU，包含特征标准化、完整模型前向、几何金字塔及 HDR 解码；不包含原始 CPU NPZ 几何生成。Host：另外包含布局转换、上传、下载；不包含磁盘读取、模型加载或首次编译。所有调用同步计时。
不同 GPU 上的质量评测可能同期执行，属于共享服务器实测，不是严格整机独占硬件基准。模型未导出到优化部署引擎，不能把 eager 与原生 RT 的差距全部归因于网络架构。
显存为独立方法进程期间每 5ms 采样的整卡 NVML 峰值，含上下文/工作区/缓存；不是精确 allocator 峰值。

| 方法 | Resident 中位 / P95 ms/双目 | Host 中位 / P95 ms/双目 | 双目对/秒 | 采样峰值 MiB |
|---|---:|---:|---:|---:|
| Official-RT | 58.32 / 58.58 | 341.42 / 1127.09 | 17.15 | 2012 |
| Official-Weights | 122.45 / 122.73 | 206.37 / 222.18 | 8.17 | 7000 |
| PA | 138.46 / 139.21 | 240.18 / 245.19 | 7.22 | 7536 |
| C | 129.48 / 130.14 | 233.73 / 241.12 | 7.72 | 7174 |

## 相对官方的差异

| 方法 | 基线 | reuse | PSNR 差 dB | RMSE 变化 | MS-SSIM 差 |
|---|---|---|---:|---:|---:|
| PA | Official-RT | off | -3.955 | +58.7% | -0.001439 |
| PA | Official-RT | on | -4.156 | +60.3% | -0.001160 |
| PA | Official-RT | all | -4.055 | +59.5% | -0.001300 |
| C | Official-RT | off | -3.690 | +49.4% | -0.002703 |
| C | Official-RT | on | -3.866 | +49.8% | -0.002122 |
| C | Official-RT | all | -3.778 | +49.6% | -0.002413 |
| PA | Official-Weights | off | -3.037 | +48.0% | -0.001140 |
| PA | Official-Weights | on | -3.086 | +48.5% | -0.000879 |
| PA | Official-Weights | all | -3.061 | +48.2% | -0.001010 |
| C | Official-Weights | off | -2.772 | +39.3% | -0.002404 |
| C | Official-Weights | on | -2.797 | +38.7% | -0.001841 |
| C | Official-Weights | all | -2.784 | +39.0% | -0.002123 |

## 限制与复现

- 当前结论针对这三个测试场景和本轮单训练种子，不能外推为所有场景、所有随机种子或架构极限。
- 质量逐样本、逐场景及汇总 CSV 保存在本目录；原始性能重复计时保存在 performance-*.json。
- evaluate.py 为执行脚本，report.py 为聚合脚本；run-commands.txt 记录启动命令。CPU/GPU MS-SSIM 首样本对照见 cpu-gpu-metric-parity.json。
- native official 基线定义追溯至用户指定线程关联的 residual_test_report.py / residual_test_benchmark.py，不把旧实验成绩搬入本次表格。
