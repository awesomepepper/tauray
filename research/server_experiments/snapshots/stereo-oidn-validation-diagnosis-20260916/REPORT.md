# PA 验证退化诊断（2026-09-17 UTC）

## 结论

此次验证总损失升高不是所有场景等比例变差。已复现的主要机制是 coffee-maker 大面积黑背景的输出正偏置：PA 全量微调后，本地编码/解码路径不再保持接近零的黑输入响应，PU 域 MS-SSIM 对这种偏置十分敏感。训练场景几乎没有相同的大面积纯黑背景，符合场景分布差异下的泛化退化。不能仅凭此实验断言学习率、mask 正则或某一层是唯一上游原因。

## 实验边界

- 正式训练、代码、配置、数据、checkpoint 均未修改或停止。
- CPU 诊断，CUDA_VISIBLE_DEVICES 为空；未使用测试集。
- 导入正式训练冻结代码：/data3/syq/stereo-oidn-prepare-gpu1-20260916/code/stereo_oidn/train.py。
- 使用同一 Python：/data2/syq/envs/stereo-oidn-train/bin/python。
- 本目录 best.safetensors 是 epoch=0（第 1 轮），last.safetensors 是 epoch=25（第 26 轮）；快照及 SHA256/嵌入元数据保存在 results.json，不随正式任务更新。
- 原分辨率 1680×1760、FP32，同正式验证损失函数与输入契约，无训练期随机 mask 扰动；另有官方初始化 PA 对照。此官方对照不是独立的完整 mono OIDN 基线。
- 有限样本诊断，不是全验证集/测试集重新评测；详见 results.json 的逐样本记录。

## 关键证据

1. 正式全验证集总损失：第 1 轮 0.0043524，第 26 轮 0.0150806。重建项分别为 0.0020444、0.0129128，增量已解释几乎全部总损失增量；辅助项不是主因。曲线先上升后回落，并非严格单调变差。
2. coffee-maker p00 / seed330001 / reuse-on：重建项 0.00120215 → 0.02327889；MS-SSIM 0.998977 → 0.973660。reuse-off 同样 0.00121468 → 0.02329934，因此并非仅 reuse-on 或 ReSTIR 的单一模式问题。
3. veach-ajar p00：reuse-on 重建项 0.00263092 → 0.00249207；reuse-off 0.00309246 → 0.00299625。并非所有指标改善：线性 HDR MSE、PU L1 和残差一致性仍有恶化，不能说 veach 的整体画质全部更好。
4. coffee-maker 最近模型关闭跨眼传输的 local-only 重建项为 0.02328665，几乎等于原模型 0.02327889。故跨眼融合不是这个主要退化的必要条件。local-only 不等于完整官方 mono 路径。
5. coffee-maker p00 的纯黑像素占 42.118%。远离边界的黑区域内，PU RGB 响应由 [-0.00099425, -0.00032951, 0.00084414] 漂移至 [0.01112625, 0.00946029, 0.00697582]。线性域亮度仍很小，不能将“损失高若干倍”解释成肉眼画质同倍下降。
6. 仅在诊断中使用 reference 的纯黑 mask，把近期输出的黑区替换为正确值：重建项 0.02327889 → 0.00119711，减少 94.86%；反向只修正非黑区域仍为 0.02212259。此 oracle 实验仅用于归因，不是可部署修复，更没有修改训练数据或验证指标。
7. 无几何的 128×128 常量黑输入，仅走 PA 本地路径，精确复现全分辨率黑区域的上述 RGB 值。漂移可以在本地网络内独立复现；单层回退显示多个编码/解码层共同影响响应，不是已证实的单一输出 bias 参数故障。详见 black-probe.json。
8. 四个训练场景 p00 的纯黑覆盖率：bathroom 0.0325%、living-room-2 0.000051%、modern-hall 0.000879%、staircase 0.000440%；coffee-maker 验证样本为 42.118%。这支持缺少同类训练约束的解释，但这些比例是 p00 抽查，不冒充全部姿态统计。

## 数据与运行排查

- coffee-maker、veach-ajar 的 p00/p08，reuse-on/off，共 8 个样本，NPZ target 与实际采用的 reference 双分支均值逐像素一致（最大绝对误差 0）。noisy color、清理 NaN 后的 albedo、normal 均与 EXR 一致；RAW/EXR 哈希通过。详见 data-check.json。
- veach 必须读取场景级 references_by_frame 中的 65,536 SPP 补采结果。原始 samples.references 仍保留初采追溯字段；如果仅检查该字段，会误报 target 不一致。实际 NPZ 标签确实匹配补采结果，不是旧 reference。该追溯字段不一致应另行整理，但不是此次损失随 epoch 升高的原因。
- 训练主干未冻结，AdamW 固定学习率 1e-4，无学习率衰减。训练期有跨眼 dropout=0.2、mask erosion=1，验证期没有；训练总损失与验证总损失不应直接当同分布指标。但同一验证集跨 checkpoint 的差异真实可复现。
- 无 BatchNorm running stats 等 train/eval 状态差异；诊断输出均为有限值。DDP 平均按全 rank 样本数量规约，128 个验证样本可被两卡整除；单进程 CPU 也复现退化，说明这不是只能由 DDP 统计错误解释的现象。

## 后续建议（未执行）

- 保留 best，不用 last 自动替代；不能因为训练损失下降就判定泛化改善。
- 保持 validation/test 划分及损失定义不动，不把 coffee-maker 移入训练或屏蔽其黑区来降低验证损失。
- 在独立短实验中引入训练侧合法的黑/近黑响应约束或独立背景多样性数据，并对照较小主干学习率/衰减方案，检查是否保留训练收益且不丢失黑电平。是否冻结主干需要单独实验和授权，不直接改正式任务。
- 同时报告各场景重建、PU L1/MS-SSIM、HDR MSE，避免单一总分掩盖不同退化。

## 复现文件

- diagnose.py / results.json：checkpoint 快照、官方初始化、逐样本完整损失与 local-only 对比。
- spatial.py / spatial.json：黑区/非黑区误差、oracle 空间归因。
- black_probe.py / black-probe.json / scene-black-coverage.json：独立本地路径与训练分布抽查。
- check_data.py / data-check.json：NPZ 对源 RAW/EXR 的逐像素及哈希核验。
