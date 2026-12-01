# Stereo-OIDN 降噪方法总览：结构、训练、推理与实验边界

整理日期：2026-11-05。本文依据当前服务器源码、冻结的实验代码和实验记录整理；不是仅按历史聊天重新描述设计。

本文覆盖已经实现、训练或实际测试过的降噪方法，也单列已实现但尚未完成训练的方案。**实现存在、训练完成、质量测试通过、部署优化通过是四种不同状态。** 文中“完成训练”不自动意味着某方法优于其他方法。

核对时仓库 HEAD：`5eda1d41eb85d5c66a50f2b382324d13b2566b55`。工作区还包含 H16、LocalSkip、新输出头等未提交改动，因此这个提交号本身不能完整重现本文所有实现。实际实验应同时保存冻结代码、配置、checkpoint 和编译库的哈希。

## 目录

1. [术语与方法地图](#1-术语与方法地图)
2. [共同的数据、训练和评测约定](#2-共同的数据训练和评测约定)
3. [单目基线：RT、Official-Weights、Mono-FT、High-FT](#3-单目基线rtofficial-weightsmono-fthigh-ft)
4. [空间拼接与隔离带](#4-空间拼接与隔离带)
5. [早期 A、B、C 及七种组合](#5-早期-abc-及七种组合)
6. [CenteredTrunk、H4→H2 和 compact-C](#6-centeredtrunkh4h2-和-compact-c)
7. [PA 与 PA-V／W／VW](#7-pa-与-pa-vwvw)
8. [SCF-OIDN：重新组织中央投射、融合和本眼解码](#8-scf-oidn重新组织中央投射融合和本眼解码)
9. [WideCanvas：扩大中央覆盖范围](#9-widecanvas扩大中央覆盖范围)
10. [同层投射／返回：H1、H2、H4、H8、H16](#10-同层投射返回h1h2h4h8h16)
11. [LocalSkip：本眼编码特征旁路](#11-localskip本眼编码特征旁路)
12. [SCF-2Slot：中央多槽表示](#12-scf-2slot中央多槽表示)
13. [WC、FWC 和 DC6](#13-wcfwc-和-dc6)
14. [Guided Subpixel：删除全分辨率宽通道卷积](#14-guided-subpixel删除全分辨率宽通道卷积)
15. [输入信号实验：BRDF 去调制与纯 PT 数据](#15-输入信号实验brdf-去调制与纯-pt-数据)
16. [推理优化：不改变结构的另一条研究线](#16-推理优化不改变结构的另一条研究线)
17. [常见失效条件与方法选择](#17-常见失效条件与方法选择)
18. [实验状态和源码／记录索引](#18-实验状态和源码记录索引)

## 1. 术语与方法地图

### 1.1 本文的符号

| 符号 | 含义 |
|---|---|
| `H`、`W` | 单眼原始图像的高、宽；不是左右拼接后的尺寸 |
| `H2`、`H4`、`H8`、`H16` | 分别指 `H/2×W/2`、`H/4×W/4` 等空间尺度，宽高同时缩小 |
| `H4→H2` | 在 H4 把本眼特征投到中央，在 H2 把中央特征取回本眼 |
| `L / R / M` | 左眼、右眼、中央坐标系 |
| `B` | 双目样本对的 batch size；双眼独立阶段常展平成 `2B` |
| 9 通道输入 | PU 域颜色 RGB＋预处理后的 albedo RGB＋normal XYZ |
| `splat` | 源像素决定投到目标哪些位置；通常向四邻域散射、累积并归一化 |
| `gather` / backward warp | 目标像素决定去源图什么位置取值；通常双线性采样 |
| `support` | 几何投射实际留下的有效支持，不等于学习到的 importance |
| WideCanvas | 扩大中央计算画布，不改变本眼图像分辨率 |
| Reuse-on/off | **渲染器**是否使用双目样本复用；不是降噪网络中的双目融合开关 |
| Direct / Residual | 局部融合输出直接替换输入，或作为残差加回输入；二者计算图不同 |

“双眼只调用一次网络”不等于“只算一只眼的计算量”。`batch=2` 仍会计算两眼；空间拼接仍有两眼面积；只有真正共享中间表示，才可能减少重复的深层计算。

### 1.2 方法演进关系

```text
官方 OIDN 单目 U-Net
├─ 原生 RT：Fast / Balanced / High
├─ 官方权重的 PyTorch 单目推理 → Mono-FT / High-FT
├─ 空间横向拼接＋隔离带：不训练，研究调用方式与边界
├─ 早期双目增强：A / B / C → AB / AC / BC / ABC
├─ 中央共享主干
│  ├─ CenteredTrunk H4 / H2 / fast
│  ├─ H4→H2 → compact-C
│  └─ PA → PA-V / PA-W / PA-VW
│       └─ SCF：投射前 importance＋对称 concat fusion＋本眼解码
│           ├─ WideCanvas
│           ├─ H1→H1 / H2→H2 / H4→H4 / H8→H8 / H16→H16
│           ├─ LocalSkip：Direct / Residual
│           ├─ 2Slot：两槽中央表示
│           └─ H8 / H16 LocalSkip＋Guided Subpixel 轻量输出头
└─ 不建中央坐标系的双目网络
   ├─ WC：backward warp → concat → 单目式 U-Net
   ├─ FWC：forward splat → concat → 单目式 U-Net
   └─ DC6：左右输入直接通道拼接 → 一次 U-Net → 6 通道

横向研究线：官方初始化、全图训练、曝光／损失一致性、原生式推理优化
```

这是设计关系图，不表示所有箭头都采用父模型 checkpoint 续训。大多数早期独立架构从官方权重重新初始化；最新轻量头明确继承已训练的 LocalSkip 主干。

### 1.3 先避免五个命名误会

- 早期 **C** 是 H8/H16 中央特征残差方法；后来的 **H4→H2-C** 是 compact 传输压缩，两者不是同一模型。
- **WC** 表示 Warp-Concat；**WideCanvas** 是中央画布扩宽。两者不能都简称 WC。
- 原 **PA 已有投射后的中央融合 importance**；PA-W 新增的是**投射前、源坐标系中的 importance**。
- **LocalSkip 不等于 PA-V**：前者使用已有编码特征做短旁路，后者额外执行完整本眼深层计算。
- SCF-H4→H4 与早期 CenteredTrunk-H4 都在 H4 返回，但投射、融合、有效性处理不同，不能因尺度一样就视为同一模型。

## 2. 共同的数据、训练和评测约定

### 2.1 当前主要对照的数据协议

主要后期 ReSTIR 对照使用六个训练场景：`bathroom`、`living-room-2`、`modern-hall`、`staircase`、`bathroom2`、`living-room`。`kitchen` 为未见测试场景，不设验证集；固定预算训练结束后评测最终权重，而不是用 kitchen 选 best checkpoint。

每种 reuse 模式的训练集为 `6 场景×16 状态×2 noisy seeds=192 双目对`。Reuse-on 和 reuse-off 分开训练。使用修正渲染算法后的采集／reference；更早的错误渲染批次及早期 train/validation 划分不属于这个协议。

近期主要实验采用每眼 `1680×1760` 全图、2000 轮、全局 batch 8 对、官方式 Adam 与 OneCycle 调度，最大学习率 `5e-5`。双卡时通过每卡 micro-batch 和梯度累积维持**全局** batch，不是简单翻倍。历史初版、纯 PT 扩展、初始化诊断等有不同配置，不能套用这个数字。

### 2.2 哪些保持官方一致，哪些是项目调整

| 内容 | 约定与边界 |
|---|---|
| 单目主干 | Balanced 系列保留对应官方 U-Net 的层、通道及可复用权重；High-FT 使用 High 主干，不冒充 Balanced |
| 初始化 | Balanced 使用经过哈希检查的 `rt_hdr_calb_cnrm.tza`；结构新增参数另行初始化 |
| 输入处理 | 使用官方 PU 变换和对应辅助特征约定；不能把线性 HDR 直接当 PU 输入 |
| 损失 | 后期协议调用官方 L1＋MS-SSIM 实现与五尺度等权配置，不沿用早期自制 MS-SSIM |
| 曝光 | 双眼逐眼估计后取几何平均共享；训练曝光来源遵循相应训练脚本，推理只能用 noisy，不用 reference |
| 样本组织 | 成对增强、成对损失／batch；几何、图像、法线变换保持一致 |
| 新增结构 | importance、中央融合、几何路由、LocalSkip、新头不是官方单目网络原有模块 |
| 全图训练 | 为保留双目对应与有效覆盖采用全图；不声称完全复现官方原始数据规模、裁块策略和训练总预算 |
| 主干冻结 | 正式对照通常全网可训练；canonical warm-start 冻结实验是独立路径，不混入正式模型 |

```text
训练：noisy L/R ＋ clean reference ＋ auxiliary ＋ depth/cameras
                         │
                配对增强、匹配的曝光与 PU
                         │
                 双目或单目式网络
                         │
              两眼输出与 reference 计算损失
                         │
                两眼／样本归约 → 更新共享参数

推理：当前 noisy L/R ＋当前 auxiliary／geometry
                         │
                 不读取 clean reference
                         │
                 曝光／PU → 网络 → 逆 PU／曝光
                         │
                    双眼线性 HDR 输出
```

### 2.3 质量与性能分别怎么比较

质量分四组：kitchen 未见场景、训练场景旧姿态＋旧噪声、旧姿态＋新噪声、新姿态＋新噪声。后两者检验噪声／姿态泛化，不能只报训练输入重建结果。

主要指标为线性域 **HDR RMSE**，以及固定 Hable＋sRGB 显示流程下的 **sRGB PSNR、SSIM**。一般先逐眼计算，再按约定平均；不能把它和全数据聚合 MSE 后取对数的结果混为一谈。高亮可能在 sRGB 中饱和，所以 HDR 劣化可能比显示域指标明显。

性能至少区分：网络纯前向、GPU 常驻降噪流程、接入渲染器的真实整帧。必须记录分辨率、两眼范围、GPU、并发负载、精度、布局、预热、样本与统计方式。P95 是耗时的第 95 百分位，反映尾部延迟，不是均值。

## 3. 单目基线：RT、Official-Weights、Mono-FT、High-FT

### 3.1 原生 RT Fast／Balanced／High

直接调用原生 OIDN RT 后端，对左右眼分别执行降噪。三种质量档位是对应的官方推理路径，不应把 Fast 简单说成 Balanced 权重降低精度，也不应把 High 说成 Balanced 多跑一次。

```text
左眼 HDR＋albedo＋normal → RT filter ──→ 左眼 clean HDR
右眼 HDR＋albedo＋normal → RT filter ──→ 右眼 clean HDR
                           │
                  Fast / Balanced / High
                  内部曝光、输入变换、网络、输出变换
```

这是部署参考：包含专用卷积、张量布局和融合等后端优化。两眼没有特征通信。RT 执行区间内通常还包含内部自动曝光及输入／输出变换，所以它不等于一个只接收 PU 张量的 PyTorch `forward()`。

### 3.2 Official-Weights：同权重，不同执行后端

历史表格中的 `Official-Weights` 通常指**官方 Balanced 权重的 PyTorch 双眼独立推理**，不是原生 RT API。两眼可以顺序执行，也可以展平为 batch=2；理想数学模型上各样本独立，但精度、卷积算法和边界处理等实现条件必须核对。

```text
noisy L/R → 双眼共享曝光 → 官方 PU／辅助处理
                                  │
                           [2B,9,H,W]
                                  │
                       同一套单目 U-Net 权重
                                  │
                           [2B,3,H,W]
                                  │
                        拆回 L/R → 逆变换
```

与默认原生 RT 的差异可能来自曝光策略、后端精度和变换边界，不全是“同一网络只改了维度”。

### 3.3 Mono-FT 与 High-FT

Mono-FT 使用 Balanced 官方初始化后在项目数据上微调；High-FT 对应 High 主干及其官方初始化。每只眼的空间推理仍是单目网络，没有另一眼的像素或特征输入。

```text
训练双目对
   ├─ 左眼 → 单目网络 ─→ 左眼损失 ─┐
   └─ 右眼 → 同一网络 ─→ 右眼损失 ─┴→ 联合更新同一套权重
          ↑
       共享曝光、配对增强、共同 batch 与优化器
```

“Mono-FT”虽然空间计算独立，训练和预处理仍有成对耦合：共享曝光、配对增强、样本分组及梯度归约。若拆成单眼数据，只有这些条件也保持等价，才能视为相同训练问题。

另做过将 Mono-FT 权重导入原生 RT 的部署补测：它是**部署后端变化**，不是新模型。原生实现与 PyTorch 可能有数值差异，仍需质量验收；该实验说明“PyTorch 版本慢”不等于“单目微调结构天生比 RT 慢”。记录见 [原生 FT 实验](</data2/syq/stereo-oidn-native-ft-20261021/RESULTS-with-native-ft.txt>)。

## 4. 空间拼接与隔离带

### 原理和实际测试方式

把两眼在图像宽度方向拼起来，中间放足够宽的隔离带；一次调用原版单目 U-Net，输出后裁出两眼。输入／输出通道仍是 9／3，不是 DC6 的 18／6。

```text
已预处理左眼 9ch       全零隔离带       已预处理右眼 9ch
       │                  │                   │
       └──────────────────┼───────────────────┘
                          ▼
              [ 左眼 │ 256 列零带 │ 右眼 ]
                          │
                 原版官方权重单目 U-Net
                          │
              [ 左输出 │ 丢弃零带 │ 右输出 ]
                          │
                   两眼分别逆变换
```

实测每眼 1680×1760，256 列隔离后的总宽为 3616；先估计双眼共享曝光，不在拼接后的大图上重新估计。测试过无隔离、256、512 列。

### 结论与局限

固定曝光替换另一眼内容的诊断表明，256／512 隔离在测试样本上阻断了跨眼影响。但零带内部也会经过卷积和 bias，不能模拟“两张独立图在每层边界都重新 padding”，所以内侧边界仍与独立推理不同。

它主要是**调用方式实验，不是真正的双目信息融合**。隔离越充分，两眼越独立；还要多算隔离带，不能预期一次调用就省一半计算。该轮 FP16 eager GPU 流程中，batch2 为 78.303 ms，256 隔离为 84.107 ms；此为特定历史协议，不是最新原生后端整帧数据。

未训练新权重。完整四组质量、边界扰动验证和性能口径见 [隔离拼接报告](</data2/syq/stereo-oidn-official-six-20260919/concat-guard-20260928/REPORT.md>)。

## 5. 早期 A、B、C 及七种组合

这些是仓库保留的早期双目增强方法，不是当前中央共享主干系列的别名。单独 A、B、C 加 AB、AC、BC、ABC，共七种架构组合；`-exact` 等诊断身份不另算一种组合。

### 5.1 A：决策层复用

A 让双目对应帮助决定本眼采用哪些降噪残差专家，而不是把另一眼 RGB 直接当作本眼最终颜色。专家残差在本眼生成，包含零残差及不同分辨率处理分支；跨眼传递主要作用于路由决策。

```text
本眼原生单目解码特征 ─→ 本眼多尺度 RGB 残差专家 ─────┐
         │                                         │
         └─→ 本眼路由概率                           │
另一眼路由概率 ─→ 几何 warp／有效性约束 ─→ 决策融合 ─┤
                                                   ▼
                                组合本眼专家 → 本眼输出
```

目的：利用另一眼提供的决策线索，同时避免直接搬运源眼 RGB。局限：仍依赖对应和掩码，不能像共享中央主干那样明显减少两眼深层 U-Net 的重复计算。

### 5.2 B：H4 特征适配器

B 在 H4 的 48 通道编码特征上引入另一眼的对齐信息，以受控残差改变本眼特征，然后执行后续网络。门控关闭时可以退化回原单目路径。

```text
本眼 H4×48 ────────────────────────┐
另一眼 H4×48 → warp → mask → adapter ─┤ 加性残差
                                    ▼
                           本眼后续编码／解码
                                    ▼
                                本眼 RGB
```

它是“本眼网络中插入双目适配”，并非“把两眼合成一个中央主干”。

### 5.3 C：H8/H16 中央特征残差

早期 C 把 H8、H16 特征投到中央，形成中央信息，再返回各眼作为残差注入。原生本眼特征仍构成基础，不等于后来只运行一次中央深层主干的 SCF。

```text
左／右原生单目特征快照
   ├─ H8 特征 ─→ 中央 splat／融合 ─→ 返回本眼 H8 残差 ─┐
   └─ H16 特征 → 中央 splat／融合 ─→ 返回本眼 H16 残差 ─┤
                                                      ▼
                                  注入本眼基础路径 → 解码
```

`exact` 版本使用离线中央相机信息作为质量诊断，不是普通实时双眼输入就能获得的免费数据。

### 5.4 AB／AC／BC／ABC 如何组合

组合不是无约束的 A→B→C 串接。三路读取同一个不可变的原生单目快照，避免已经跨眼传递的特征再次循环传播。

```text
原生单目编码／解码快照（固定来源）
   ├─ B：H4 特征候选 ───────────────────┐
   ├─ C：独立 H8/H16 中央残差 ──────────┤→ 特征基础 → 解码
   └─ A：本眼专家＋双目路由 ────────────────────────┤
                                                    ▼
                                                  最终输出

分别启用 A、B、C、AB、AC、BC、ABC；关闭分支应退化到对应子模型。
```

实现入口为 [models.py](../stereo_oidn/models.py)。保留代码和注册项不代表这七种都已经按当前六场景协议重新训练、重新部署计时。

## 6. CenteredTrunk、H4→H2 和 compact-C

### 6.1 CenteredTrunk 的核心变化

左右眼前端仍分别编码，但中间深层部分合并到中央只计算一次，返回后继续本眼解码。中央阶段 batch 为 B，眼空间阶段为 2B。

```text
左眼输入 → 左眼前端 ─┐
                    ├─ 各眼投到中央 → 中央融合 → 一个共享深层主干 ─┐
右眼输入 → 右眼前端 ─┘                                          │
                      ┌─────────────────────────────────────────┘
                      ▼
              返回两眼＋本眼 skip
                 ├─ 左眼解码 → clean L
                 └─ 右眼解码 → clean R
```

早期 H4 版本在 H4 投射并返回；H2 版本在 H2 投射并返回。包含硬深度筛选、中央融合、返回抑制和浅层本眼替代路径。`fast` 变体缩减返回门控及局部投影，是保留的速度消融，不应自动替代正式身份。

### 6.2 H4→H2：延迟分叉

在 H4 合并，中央继续解码到 H2 再返回。目的是把更多解码计算留在中央共享，但需要解决如何在返回后使用本眼 H2 skip。

```text
左右 pool2：H4×48
         │
    投射 → 中央融合
         │
    中央深层编码／解码 → H4×96
         │
    中央 H2 解码 → H2×64
         │
    gather 回左右眼
         │
    concat 本眼 pool1：H2×32
         │
    1×1 eye_fusion → H2×64
         │
    本眼全分辨率解码 → RGB
```

### 6.3 H4→H2-C：压缩传输

在返回前插入 `64→16` 的学习投影，减少 gather 的特征宽度；返回后与本眼 32 通道 skip 拼接并恢复到 64 通道。

```text
中央 H2×64 → 1×1 压缩为 H2×16 → gather
                                      │
本眼 H2×32 ────────────────────────────┤ concat
                                      ▼
                              1×1 融合 → H2×64
                                      │
                                  全分辨率解码
```

收益目标是减少传输量，代价是通道瓶颈和新融合层。`transfer_channels` 可配置，不是所有 H4→H2 都压缩为 16。注册的 compact 对照使用 16。

这两种后返回融合会改变原官方 skip 卷积的结构，因此后续引入了 PA。

## 7. PA 与 PA-V／W／VW

### 7.1 PA：把官方 H2 卷积分成两个线性项

官方 H2 解码首层对 `[上采样深层特征96，本眼 pool1特征32]` 做 `3×3 Conv 128→64`。PA 利用卷积对输入通道的线性可加性，把它拆为中央深层项和本眼 skip 项。

```text
L/R pool2 H4×48 → 硬深度 splat → 原中央融合 → 中央主干
                                                        │
                                                     H4×96
                                                        │ 上采样
                                                     H2×96
                                                        │
                                   dec_conv2a 的中央权重：96→64
                                      无 bias、无 ReLU，保留符号
                                                        │
                                           中央 preactivation H2×64
                                               ┌────────┴────────┐
                                          gather L          gather R
                                               │                 │
                                             gate              gate
                                               │                 │
本眼 pool1 H2×32 → 同一 dec_conv2a 的 skip 权重 32→64＋bias ────────┤
                                               │                 │
                                      两项相加 → ReLU    两项相加 → ReLU
                                               │                 │
                                          dec_conv2b        dec_conv2b
                                               │                 │
                                            H 解码            H 解码
                                               │                 │
                                            clean L           clean R
```

简写为：`ReLU(gather(Conv_center(Z))·gate + Conv_skip(P) + bias)`，然后执行 `dec_conv2b`。

中央传输仍为 64 通道，不是 compact。共享原 `dec_conv2a` 参数切片，没有随机的返回后 1×1 eye_fusion。相同坐标且 gate=1 时，拆分的线性项可还原对应卷积；但**卷积和几何 warp 一般不交换**，因此不意味着整个 PA 等价于两眼独立 OIDN。

当 gate=0，原 PA 丢失中央深层项，只剩浅层 skip，**不是完整单目网络回退**。

### 7.2 PA-V：增加完整本眼深层回退

V 使用相同官方主干参数，再对本眼 pool2 执行私有深层计算，产生本眼 preactivation。根据门控在中央返回和本眼深层结果之间混合。

```text
中央路径 → 返回 preactivation ──× gate ─────────┐
                                               ├─ 相加 → 本眼 PA 解码
本眼 pool2 → 完整本眼深层路径 ──× (1−gate) ──────┘
```

它增加深层计算，但共享权重，不必增加一套独立主干参数。原来的跨眼安全掩码仍保留；V 不是“去掉遮挡限制”。收益目标是阻断中央路径时仍有完整本眼推理，代价是抵消一部分共享主干节省。

### 7.3 PA-W：投射前学习权重＋深度窗 soft splat

W 在源位置预测 importance，再参与投射累积；保留原 PA 中央融合和返回解码。现有实现用 log-depth、有效掩码及二维坐标这 4 个几何通道，经 `4→16→1` 预测有界 logits。

```text
源几何 4ch → importance 网络 → 有界 logits ─────────┐
                                                  │
源 H4 特征＋源深度 → 最近深度与 5% 深度窗 → soft splat
                                                  │
                                    原 PA 中央融合／主干／返回
```

候选投射权重包含双线性权重、相对深度衰减和 `exp(logit)`；相对深度窗口为 5%，温度为 0.01。支持度不包含 learned importance，避免模型单纯调大 importance 就伪造几何覆盖。

原 PA 的 post-splat importance 与这里的 pre-splat importance 都是学习权重，但作用位置和能解决的碰撞问题不同。W 并未把三个模块都替换成 StereoFG。

### 7.4 PA-VW 与对照意义

VW 同时启用 V 和 W。

| 方法 | 投射 | 中央融合 | 中央失效后的深层信息 |
|---|---|---|---|
| PA | 原硬深度筛选 | 原对称融合 | 无完整本眼深层回退 |
| PA-V | 同 PA | 同 PA | 增加完整本眼深层回退 |
| PA-W | 学习权重＋深度窗 soft splat | 同 PA | 同 PA |
| PA-VW | 同 W | 同 PA | 同 V |

这组消融用于拆分“投射分配”和“本眼回退”的作用，不能把它们事后改名为 SCF。代码见 [pa_variants.py](../stereo_oidn/pa_variants.py)。

## 8. SCF-OIDN：重新组织中央投射、融合和本眼解码

### 8.1 三处结构变化

SCF 是 Stereo-CenterFusion OIDN。借鉴 StereoFG 的空间投射／融合思路，中央主干仍来自官方 OIDN；不是复现 StereoFG 的时序帧生成任务。

1. 源位置预测 importance，使用 normalized soft splat；本眼有效信息不因另一眼不可见就一律删除。
2. 中央左右眼特征使用学习到的 concat residual fusion，而不是仅学习一个左右标量混合比例。
3. 中央特征先返回本眼，再与本眼 skip 拼接，执行完整的官方本眼解码卷积；不沿用 PA 的“中央先卷积、返回有符号 preactivation”安排。

```text
左眼 pool2 H4×48                         右眼 pool2 H4×48
       │                                        │
源几何 → importance                       importance ← 源几何
       │                                        │
    soft splat                               soft splat
       └──────────────────┬─────────────────────┘
                          ▼
             中央 L48＋R48＋support L/R：98ch
                          │
             对称 concat 残差融合 → 中央 H4×48
                          │
             一个中央主干：H4→H8→H16→H4
                          │
                        H4×96
                          │ 中央上采样
                        H2×96
                 ┌────────┴────────┐
               gather L          gather R
                 │                 │
            concat 本眼32     concat 本眼32
                 │                 │
             128→64→64         128→64→64
                 │                 │
              H 解码            H 解码
                 │                 │
              clean L           clean R
```

### 8.2 importance、融合和支持度的具体含义

当前基础 SCF 的 importance 输入为归一化 log-depth、visibility、二维中央投影坐标，共 4 通道；`4→16→1`，logits 经 `12·tanh` 限幅。它不是直接观察 RGB 纹理的任意重要性网络。

当前 `importance_splat` 累积 `双线性几何权重×exp(logit)` 并归一化，FP32 累积；基础及所核对的 WideCanvas 实现**没有 PA-W 的 5% 硬深度窗口**。深度参与几何与 importance 条件，不等于做了相同的 Z 筛选。

中央融合包含支持归一化的均值基础和学习残差；残差分别计算 `(L,R,sL,sR)` 与 `(R,L,sR,sL)` 后取平均，避免偏爱某一眼。H4 时为 `98→48→48`，最后层零初始化，初始残差为零。

返回时不仅检查坐标是否有效，还采样实际 `coverage` 得到 `returned_support`。坐标在画布内，不代表那里有有效特征。SCF 不默认增加完整本眼深层旁路。

实现见 [scf_model.py](../stereo_oidn/scf_model.py)、[scf_geometry.py](../stereo_oidn/scf_geometry.py)。

## 9. WideCanvas：扩大中央覆盖范围

### 原理

左右眼看得到的表面投影到中央相机后，可能超出原本有限宽度的中央画布。此时不论 importance 多好，都不能从被裁掉的中央位置取回特征。WideCanvas 给中央左右增加空间，保留本眼分辨率和原像素尺度。

```text
原中央画布：       ┌──────────────────────┐
本眼投射范围：  ←──┤ 有效部分被画布裁断   ├──→
                  └──────────────────────┘

扩宽中央画布：┌────────┬──────────────────┬────────┐
              │ 左扩展 │ 原中央坐标区域   │ 右扩展 │
              └────────┴──────────────────┴────────┘
                       │
             在扩宽域 splat／融合／主干
                       │
             用匹配的中央坐标返回原尺寸双眼
```

### 数值和边界

当前常用实测布局是单眼宽 1680、中央左右各增加 512，即中央宽 2704，高仍为 1760。面积约为原中央的 **1.61 倍**。不能把历史讨论中的“1.4 倍”当作所有当前实验的实际尺寸；以配置中的 padding 和最终 canvas 为准。

画布尺寸需满足网络的池化对齐。坐标归一化也必须一起改；已有实现还保持原 importance 条件坐标的语义，避免只改画布却同时悄悄缩放 conditioning。

固定旧权重扩大画布和从官方初始化重新训练 WideCanvas 是两种实验。前者可验证“旧条带是否因越界”，后者检验新覆盖条件下的适应能力。固定权重有效，不等于重训没有价值；固定权重无效，也不能直接否定扩宽。

局限：不修复无效深度、投射空洞、多表面混合，也不保证中央画布涵盖任意近距离物体。面积增幅只作用于中央区域计算，不等于整个网络同增 61%。

## 10. 同层投射／返回：H1、H2、H4、H8、H16

### 10.1 为什么尝试同层返回

SCF H4→H2 的投射使用 H4 采样，返回使用 H2 采样。这两层的像素中心和深度采样不同，尤其在轮廓、遮挡和薄结构附近，可能出现“返回点有效，但对应中央内容没有由同一批表面样本建立”的情况。

H4→H4 先在 H4 返回，再在本眼坐标上采样。它保持许多参数形状不变，却改变计算顺序，不应直接作为旧架构 optimizer 的无缝 resume。

```text
H4→H2：H4 splat → 中央 H4 输出 → 中央上采样 H2 → H2 gather → 本眼解码

H4→H4：H4 splat → 中央 H4 输出 → H4 gather → 本眼上采样 H2 → 本眼解码
```

同层并不意味着 splat 与 gather 互逆：散射碰撞、双线性混合、空洞和有限画布仍存在。

### 10.2 各尺度的切分位置

下表为 Balanced 主干对应的典型特征宽度；可以和 WideCanvas 组合。表中返回通道不是源通道。

| 版本 | 本眼投射特征 | 中央计算范围 | 返回特征 | 返回后的主要本眼计算 |
|---|---|---|---|---|
| H1→H1 | H×32，前段编码后 | pool 到 H16，再解码／上采样回 H | H×64 | 原全分辨率输出尾部 |
| H2→H2 | pool1，H2×32 | H2→H16→H2 | H2×64 | H2→H 输出 |
| H4→H4 | pool2，H4×48 | H4→H16→H4 | H4×96 | H4→H2→H |
| H8→H8 | pool3，H8×64 | H8→H16→H8 | H8×112 | H8→H4→H2→H |
| H16→H16 | pool4，H16×80 | H16 bottleneck | H16×96 | H16→H8→H4→H2→H |

```text
H8：L/R 编码到 pool3 H8×64
                  │
          H8 splat／融合 → 中央 H8×64
                  │
           enc4 → pool4 H16×80
                  │
             bottleneck H16×96
                  │
      上采样＋中央 H8 skip → dec4 → H8×112
                  │
              H8 gather
                  │
      本眼 H4 解码 → H2 解码 → H 输出

H16：L/R 编码到 pool4 H16×80
                  │
          H16 splat／融合 → 中央 H16×80
                  │
             bottleneck H16×96
                  │
              H16 gather
                  │
      本眼 H8 解码 → H4 解码 → H2 解码 → H 输出
```

H16 并没有新增 H32。投射越深，通常路由像素越少、扩宽中央画布的额外成本越低，但本眼先各自完成的编码更多，共享范围更小。

### 10.3 计算与质量的权衡

路由成本粗略与 `像素数×通道数×采样邻居数` 相关。尺度从 H4 到 H8，像素减为四分之一，即使通道从 48 增至 64，源特征元素数仍下降。实际速度还受原子碰撞、覆盖稀疏性、缓存、布局和 kernel 启动影响。

浅层融合有较精细的纹理和几何分辨率，但计算密集、噪声更原始；深层融合更便宜、更偏上下文，但很难直接交换精细高频。没有“所有任务上越浅／越深必然更好”的结论。

源码与详细分层见 [H4](scf_h4_return.md)、[H1](scf_h_full_resolution.md)、[H8](scf_h8.txt)、[H16](../../../docs/scf_h16.txt)。

## 11. LocalSkip：本眼编码特征旁路

### 11.1 要解决什么

纯中央路径可能在投射、融合、返回时损失本眼信息。LocalSkip 把投射层的本眼编码特征直接送到返回位置，与中央返回特征做卷积融合，再进入本眼解码。

```text
本眼投射层特征 ─────→ splat → 中央主干 → gather ───┐
         │                                       │
         └──────────── 本眼局部旁路 ──────────────┤ concat
                                                 ▼
                                      3×3 Conv → ReLU
                                                 │
                                      3×3 Conv（有符号）
                                                 │
                                         本眼后续解码
```

它使用已经计算的编码特征，不再跑一遍完整本眼 bottleneck。仍会新增局部卷积，但通常比 PA-V 的完整深层旁路更轻。

### 11.2 Direct 与 Residual

令返回特征为 R，本眼特征为 P，融合网络为 F：

- Direct：`Y = F(concat(R,P))`。
- Residual：`Y = R + F(concat(R,P))`。

最后一层都保持有符号输出，不额外加 ReLU。Direct 用适配的 Dirac 初始化，让初始路径近似／在适用的非负特征上还原原返回；Residual 的最后层置零，初始残差为零。这不是“Direct 随机抛弃已有模型”。

| 版本 | 返回通道＋本眼通道 | 融合层 |
|---|---:|---|
| H4 LocalSkip | 96＋48＝144 | 3×3 144→96，ReLU，3×3 96→96 |
| H8 LocalSkip-Direct | 112＋64＝176 | 3×3 176→112，ReLU，3×3 112→112 |
| H16 LocalSkip-Direct | 96＋80＝176 | 3×3 176→96，ReLU，3×3 96→96 |

H8、H16 分别新增 290,528 和 235,200 个融合参数。通道多不意味着 H16 更慢，因为 H16 的像素数只有 H8 的四分之一。

LocalSkip 提供本眼信息入口，但不保证中央路径失效时输出严格等价于完整 Mono-FT。它也不是按动态“边缘宽度”裁一个固定边框，所有像素都可以学习使用本眼特征。

实现见 [H4](../stereo_oidn/scf_h4_localskip_model.py)、[H8](scf_h8_localskip.md)、[H16](../../../docs/scf_h16_localskip.txt)。

## 12. SCF-2Slot：中央多槽表示

### 原理

单个中央像素可能收到不同表面的投射。若立即平均成一份特征，后续主干难以恢复被混合的信息。2Slot 在源位置预测两槽分配概率，各槽分别 soft splat 和左右融合，再把两槽通道拼起来送入一个联合中央主干。

```text
源 H4×48＋几何4ch → slot assignment → 槽0／槽1概率
源 geometry ─────→ importance                │
源特征 ─────────────────────────────────────┤
                            ┌───────────────┴──────────────┐
                         槽0 splat                     槽1 splat
                            │                              │
                     左右对称融合                    左右对称融合
                            │48ch                          │48ch
                            └────────── concat ────────────┘
                                          │96ch
                             扩展输入的一个中央主干
                                          │
                                    H4 gather → 本眼解码
```

它不是两套完整主干，也没有先把 96 通道压回 48 再进入旧主干。`enc_conv3` 输入从 48 扩为 96；对应中央 skip 卷积输入从 160 扩为 208，其他层按实现保留。

初始化先验证官方权重，再把受影响的输入权重分块复制为半权重，使两个相同槽合起来保持原尺度。槽分配不是恒定的两个 bias，而是输入相关的学习概率。

局限：槽不天然等于前景／背景，可能塌缩或错误分配；增加路由、存储和部分卷积成本。importance 与槽分配也不是同一量：几何支持不包含 importance，槽内支持会包含槽分配，联合覆盖另行记录。

实现和初始化细节见 [scf_2slot.txt](scf_2slot.txt)、[scf_2slot_model.py](../stereo_oidn/scf_2slot_model.py)。

## 13. WC、FWC 和 DC6

### 13.1 WC：先 backward warp，再 concat

每只目标眼根据自身深度、相机和另一眼深度，找到另一眼的对应位置；把已预处理的另一眼 9 通道采样到本眼，加入有效性掩码。每眼输入成为 `本眼9＋对眼9＋mask1＝19` 通道，再执行单目式 U-Net 输出本眼 RGB。

```text
左眼原生9 ─────────────────────────┐
右眼9 → 按左眼目标点 backward warp ─┤ concat19 → U-Net → clean L
                         mask1 ────┘

右眼原生9 ─────────────────────────┐
左眼9 → 按右眼目标点 backward warp ─┤ concat19 → 同权 U-Net → clean R
                         mask1 ────┘
```

两眼可合成 batch2 调用，但仍有两条完整 U-Net 计算。没有中央主干。当前 backward 实现对非零双线性采样 tap 做保守深度一致性检查，拒绝不可靠来源。

初始化保留官方单目输入权重和末端 skip 权重，新增对眼／mask 连接置零，初始行为可还原单目；增加 8,640 参数。之后全网训练，让网络逐步学习使用另一眼。

### 13.2 FWC：换成 forward splat

由源眼像素投射到目标眼，逐个目标 tap 检查可见深度，累积有效贡献并归一化。碰撞是加权均值，不是直接求和；空洞是零对眼特征＋coverage mask。没有学习 importance，也没有中央坐标系。

```text
源眼9＋源深度 → 反投影 → 投到目标眼四邻域
                                   │
                         逐 tap 目标深度检查
                                   │
                         FP32 累积／归一化
                                   │
本眼9 ──────────────→ concat [本眼9, 投射9, coverage1]
                                   │
                              19→3 U-Net
```

与 WC 的差异不止换一个 `warp` 名字：backward 是目标驱动的采样，forward 是源驱动的散射，碰撞、空洞和可见性判定都会不同。FWC 使用逐 tap 接受，旧 WC 要求参与采样的非零 tap 都满足相应约束。

仍从官方单目权重重新初始化，不从已训 WC 或 SCF 热启动。初始化同 WC 的零新增连接。CUDA 原子累积允许小的次序相关数值差异，不保证逐位确定性。

### 13.3 DC6：不 warp，直接通道拼接

把左右眼 9 通道在**通道维**拼为 18，一次 U-Net 输出 6 通道，前三通道为左眼、后三通道为右眼。

```text
左眼9 ─┐
       ├─ concat 通道 → H×W×18 → 一个 U-Net → H×W×6
右眼9 ─┘                                          │
                                      ┌───────────┴───────────┐
                                    前3ch                   后3ch
                                      │                       │
                                    clean L                 clean R
```

这里的图像面积仍是 H×W；与空间横向拼接不同。无显式深度 warp，不需要中央 splat/gather；但网络必须用有限感受野自己处理左右视差，且不天然具备左右交换等变性。

初始化把官方输入通道权重复制到左右两半，各乘 0.5；末端原始输入 skip 同样半权重复制；3 通道输出权重／bias 复制为 6 通道。起点是对双眼输入的对称混合，不等价于两套独立官方单目网络。新增 8,643 参数。

源码见 [warp_concat.py](../stereo_oidn/warp_concat.py)、[direct_concat.py](../stereo_oidn/direct_concat.py)；FWC 的冻结协议见 [PROTOCOL.txt](</data3/syq/stereo-oidn-forward-warp-concat-20261015/PROTOCOL.txt>)。

## 14. Guided Subpixel：删除全分辨率宽通道卷积

### 14.1 原输出尾部为什么贵

原网络在本眼 H2 得到 64 通道后，先上采样到全分辨率，再 concat 原始 9 通道，执行 `73→64→32→3` 的全分辨率卷积。这部分像素最多，即使中央路由已很便宜，仍可能成为主要瓶颈。

```text
H2×64 → 上采样到 H×64 ─┐
本眼 H×9 ──────────────┤ concat H×73
                       ▼
             3×3 73→64 → ReLU
                       │
             3×3 64→32 → ReLU
                       │
             3×3 32→3 → 全分辨率 PU RGB
```

### 14.2 GS32：在 H2 完成高分辨率重建

将原始 9 通道做 PixelUnshuffle×2，空间降到 H2，通道变为 36，保留每个 2×2 子像素的原始值；与 H2×64 特征 concat 后，在 H2 计算，最后输出 12 通道并 PixelShuffle 成全分辨率 RGB。

```text
SCF H8 / H16 LocalSkip 主干
              │
         本眼 H2×64 ─────────────────────┐
                                        │
本眼 H×9 → PixelUnshuffle×2 → H2×36 ─────┤ concat
                                        ▼
                                     H2×100
                                        │
                            3×3 Conv 100→32＋ReLU
                                        │
                            1×1 Conv 32→12（有符号）
                                        │
                                PixelShuffle×2
                                        │
                                  H×3 PU RGB
                                        │
                                  逆 PU／曝光
```

这不是先输出 H2 RGB 再调用一个独立超分模型。H2 中保留 64 通道语义特征和 36 通道子像素引导，让降噪与重建联合学习。

PixelUnshuffle 本身是重排，不丢样本；后面的 `100→32` 是学习瓶颈，仍可能丢信息。保留的 noisy 高频包含真实细节和噪声，不能保证自动正确区分。应检查细线、纹理、薄结构、斜边、2×2 相位伪影及高亮误差。

### 14.3 GS64、GS64-32：宽度与深度对照

```text
同一个 H2×100 输入
   ├─ GS32：     3×3 100→32 → ReLU → 1×1 32→12 → Shuffle
   ├─ GS64：     3×3 100→64 → ReLU → 1×1 64→12 → Shuffle
   └─ GS64-32：  3×3 100→64 → ReLU → 3×3 64→32 → ReLU
                                                   │
                                            1×1 32→12 → Shuffle
```

GS64 检验通道容量是否不足；GS64-32 再检验额外一次空间处理的价值。不能仅根据“100→32 降得太陡”断定质量问题，输入冗余、非线性深度、感受野、子像素处理和训练也会影响结果。

三个头的卷积 MAC 约为旧全分辨率尾部的 11.9%、23.8%、31.1%；这是该局部模块的算术量，不包括重排／内存，也不是整个网络或整帧的同比速度。

### 14.4 初始化与当前训练安排

新头与原 OIDN 尾部的参数形状／计算图不同，不能直接原样加载旧尾部。当前做法：

- 继承已完成训练的 H8 LocalSkip-Direct 主干及其他保留模块，共复制 38 个张量。
- 删除原 `dec_conv1a / dec_conv1b / dec_conv0` 的 6 个权重／bias 张量。
- 新头随机初始化，固定 seed `20261105`；重建优化器，全网可训练，不只训练头。
- 三个头**均从同一个原 H8 LocalSkip 父 checkpoint 出发**，不从前一个新头训练结果继续改。
- 两张 GPU 一起顺序训练 `GS32 → GS64 → GS64-32`，reuse-on，各 2000 轮、全局 batch 8 对。
- H16 新头已实现并做过 smoke／速度测试，但用户已取消其正式训练；当前正式计划只做 H8。

本次整理时 GS32 正在训练，GS64／GS64-32 已有实现和 CPU 检查，仍须各自真实双卡 smoke／恢复检查后启动正式训练。GS32 专用优化 kernel 尚不能直接当作另外两种头的实现。

新头测速是在完成质量训练前做的，**速度已测不等于训练后质量已验收**。已有验证中，living-room 的端到端严格差异检查出现过失败；共用输入／geometry 的网络局部检查通过，不应抹去完整路径警告。记录见 [benchmark-audit.json](</data3/syq/stereo-oidn-guided-followup-20261105/benchmark-audit.json>)。

与 ESPCN 的关系是采用了低分辨率计算＋子像素重排这一类思路，同时保留 noisy/aux 引导；没有理论保证一定比 ESPCN 质量好。“H2 RGB＋独立超分”目前仅是讨论过的备选，不应列为已完成训练对照。

代码见 [基础新头](../stereo_oidn/scf_guided_subpixel.py)、[加宽／加深头](../stereo_oidn/scf_guided_variants.py)、[GS32 推理适配](../stereo_oidn/inference_guided_subpixel.py)。

## 15. 输入信号实验：BRDF 去调制与纯 PT 数据

### 15.1 BRDF 去调制：旧权重适配试验

另做过单路 beauty 的 BRDF 归一化：根据实际材质／视线和预计算 LUT 得到 RGB factor，在曝光／PU 前除掉 factor，网络输出逆变换后再乘回。目的是降低材质调制导致的信号变化。

```text
材质＋视线 → BRDF LUT → factor ─────────────────────────┐
                           │                            │
noisy beauty → 除 factor → 曝光／PU → 原降噪网络 → 逆变换 → 乘 factor
                                                            │
                                                       clean HDR
```

这是旧 Mono-FT 和 SCF-H4→H4 WideCanvas 权重的 wrapper 诊断，没有拆 diffuse/specular，没有独立 emission AOV，也没有做匹配的重训。特殊材质／无效情况回退 factor=1，但邻域网络处理不保证回退区域输出与原流程完全一致。

该试验在 19 对样本上显示原固定权重适配后 PSNR 退化，重新估计去调制后曝光也未解决；不能把更锐解释为更准确。结论只针对这个 wrapper，不足以否定完整物理分量拆分或重训方案。详见 [NOTES.txt](</data2/syq/stereo-oidn-brdf-demod-20261022/NOTES.txt>)。

### 15.2 纯 PT 训练扩展不是新架构

WC、DC6、FWC 还做过纯 PT 数据版本，使用 1／2／4／8／16 SPP、多 seed 的输入分布。对应为 960 双目训练对、400 个数据轮次、48,000 次计划优化更新；与 192 对×2000 轮的 ReSTIR 主线不能只比较 epoch 数。

```text
相同网络结构
   ├─ ReSTIR reuse-on 数据 → on 权重
   ├─ ReSTIR reuse-off 数据 → off 权重
   └─ 纯 PT 多 SPP 数据 → PT 权重
```

纯 PT、ReSTIR off、ReSTIR on 是不同输入分布，不能因都不使用某种复用就混称同一训练集。协议见 [WC/DC6-PT](</data2/syq/stereo-oidn-wc-dc6-pt-20261013/PROTOCOL.txt>)、[FWC-PT](</data2/syq/stereo-oidn-fwc-pt-20261017/PROTOCOL.txt>)。

## 16. 推理优化：不改变结构的另一条研究线

### 16.1 先区分在线准备和网络前向

```text
渲染器产生当帧 noisy / albedo / normal / depth / material / cameras
                              │
                    API 外部在线准备
          ┌───────────────────┼────────────────────┐
          │                   │                    │
    相机与中央几何       可见性／层级 grid     曝光、清理、PU、打包
          └───────────────────┼────────────────────┘
                              ▼
                         网络前向
    编码 → importance → splat → fusion → 中央主干 → gather
                              │
                LocalSkip（如有）→ 本眼解码／新头
                              │
                    逆变换、有限值检查、写回
                              │
                       色调映射／输出拷贝
                              │
                        当前双目帧完成
```

准备阶段生成坐标和有效性；**特征** splat/gather 在网络内部。不能把两者重复计时。原生 RT 内部会自己做曝光和输入／输出变换，所以“API 外部准备”不表示双方已把所有预处理都移到外部。

### 16.2 已采用或已验证的优化方向

| 部位 | 原来的主要开销 | 优化方式 | 不变的内容／验收要求 |
|---|---|---|---|
| 卷积 | 多个算子、临时张量、非最佳布局 | 借鉴 OIDN/CUTLASS，融合卷积、bias、ReLU；按层选择 tile | FP16 特征、FP32 累积等精度策略明确；不暗中加 fastMath |
| 解码拼接 | 上采样、cat、布局变换分别读写 | 融合 nearest upsample＋skip concat，使用匹配的 NHWC/HWC 路径 | 子像素位置、通道顺序和 skip 内容不变 |
| 输入／输出 | 多次清理、PU、打包和 inverse 操作 | fused RawFront、PU pack、inverse；9 实通道补齐为 16 | 补齐通道置零；权重推理侧补齐，不改训练 checkpoint |
| 曝光 | 多次归约及中间 luminance 张量 | 融合 luminance／分桶归约 | 共享曝光规则不改；归约顺序变化可能有 FP32 ULP 差异 |
| splat | 四角重复启动、index/scatter 临时量 | 源驱动 fused CUDA 散射、FP32 原子累积、元数据复用 | importance、归一化、几何 support 定义不改 |
| gather | 多次 grid_sample、临时大张量 | 特征采样、support 采样及 mask 融合 | 保留 `align_corners=False`、零边界和真实支持检查 |
| geometry | PyTorch 小算子链、重复读写 | 融合反投影／投影／有效性计算，保留对应尺度采样 | H8/H16 必须实际构建该层 geometry，不 resize H4 冒充 |
| visibility | 多次坐标／材质／法线验证 | 专用 kernel、复用数学中间量 | 材质键、法线／粗糙度／表面容差等语义不简化 |
| 相机常量 | 小矩阵 GPU 调度与同步 | 测试 CPU midpoint、紧凑上传、固定缓冲区等 | CPU/GPU 线性代数并非逐位相同；逐模型做几何与图像验收 |
| 调度／写回 | 主机空隙、多次同步和读回 | 固定存储、融合写回和有限值检查、合理日志时机 | GPU 完成且检查通过后才能向渲染器确认帧完成 |
| 启动开销 | kernel 调用和 Python 调度 | 单独测试 CUDA Graph | 不等于减少网络运算量；不是所有路径都启用 |

这些优化主要面向 A6000／SM86、明确尺寸和布局。不同 GPU、分辨率、编译器或模型必须重新验证；不能仅替换 Python 包就宣称全部生产路径默认优化。

### 16.3 StereoFG 借鉴的范围

实际参考过 [StereoFG 仓库](https://github.com/Zachary-Zuo/StereoFG)，本地记录的版本为 `85569503799cc7a632c019db122c2ac87d620e22`。借鉴包括源驱动 normalized soft splat、减少中间张量、投射前 importance、对齐后融合等。

但原 StereoFG 的任务、时序状态、边界约定和输入语义与 SCF 不同。其 gather 使用的实现不能直接替换 SCF 的 support-aware gather；也不能照搬坐标对齐／边界设置而当作等价优化。

已单独部署并测速 StereoFG，但官方样例推理有 reference/history、sky fill 等输入依赖，不是当前渲染器的无 GT 降噪替代。匹配分辨率测速用于了解计算负载，不构成 SCF 与 StereoFG 的同任务质量排名。见 [独立 benchmark 说明](</data2/syq/stereofg-benchmark-20261103/README.txt>)。

### 16.4 试过但不能默认为最终方案的内容

- 两遍 split/accumulate 的“原生式 concat-conv”候选曾更慢且超出质量门槛，未作为最终默认选择；借鉴思路不等于一定接受实现。
- CPU midpoint 早期候选曾失败，后续特定模型／场景验证通过的版本也不意味着逐位等价或通用于所有模型。
- 相机精确缓存只允许在元数据严格相同时复用静态常量，不能复用动态 depth、visibility、exposure、grid；移动相机测速不能靠静态缓存冒充。
- 全流程 Graph、小矩阵 SVD capture 等曾遇到不支持／收益不稳定；网络局部 Graph 与整个渲染桥接不是同一试验。
- kernel 数值局部接近不能替代真实双眼 HDR／sRGB 质量验收；失败记录要保留，不能把失败样本换掉后报告全通过。

### 16.5 一个近期速度锚点：不是全方法质量排名

以下是 2026-11-05 七场景、每场景 p00、reuse-on、每眼 1680×1760、GPU0 测试且 GPU1 空闲的记录。新头是训练完成前的速度原型。Fast／Balanced 来自接续同协议测试，非所有方法逐帧交错执行；数值四舍五入，阶段和总量可能有尾差。

单位均为 ms／双目帧。

| 整帧阶段 | H8 LocalSkip-Direct | H8 LocalSkip＋GS32 | RT Fast | RT Balanced |
|---|---:|---:|---:|---:|
| 渲染 | 115.78 | 114.47 | 113.24 | 114.72 |
| API 外部在线准备 | 3.27 | 3.80 | 2.13 | 2.14 |
| 前向／RT 执行 | 27.06 | 16.48 | 17.55 | 27.35 |
| 外部逆变换、检查、写回 | 0.39 | 0.43 | 0.22 | 0.22 |
| 色调映射／拷贝 | 0.68 | 0.68 | 0.68 | 0.68 |
| 桥接及其他 | 3.38 | 3.64 | 3.87 | 3.48 |
| 真实整帧 | 150.57 | 139.51 | 137.68 | 148.60 |

旧 H8 尾部换 GS32 后，单独 CUPTI 细分中的 H2→H 重建从约 13.230 ms 降至 2.539 ms，是结构减算的作用，不仅是 kernel 优化。GS32 的 2.539 ms 包括约 0.997 ms 打包、1.355 ms 3×3 卷积、0.187 ms 投影／shuffle。

RT 执行包含内部变换；CUPTI 的细分 busy time 也不能与无 profiler 的整帧墙钟直接相加。原始记录：[新头测速](</data3/syq/stereo-oidn-guided-subpixel-20261105/TABLES.txt>)、[RT Fast 接续测试目录](</data3/syq/stereo-oidn-rt-fast-20261105>)。GS64／GS64-32 不能引用 GS32 的耗时。

## 17. 常见失效条件与方法选择

### 17.1 四种量不能混成一个 mask

| 量 | 回答的问题 | 典型问题 |
|---|---|---|
| 源表面有效性 | 本眼是否有可解释的表面／深度？ | 天空、无效深度、非有限值、错误 depth 格式 |
| 双目可见性 | 另一眼是否看到同一表面？ | 遮挡、出视场、不同表面／材质 |
| 中央 support／returned support | 本眼信息是否真的投到中央并可返回？ | 画布越界、空洞、采样邻域无支持 |
| importance／学习 gate | 多个有效候选如何分配贡献？ | 权重塌缩、深度混合、不可靠贡献被放大 |

```text
本眼有表面
   ├─ 另一眼不可见：不代表本眼信息不能投到中央
   └─ 中央坐标在范围内
          ├─ 有投射支持 → 可以进一步判断内容是否可靠
          └─ 无投射支持 → gather 坐标合法也可能取不到有效信息
```

### 17.2 “边缘”是动态可靠性区域，不只是固定外框

近物体的视差更大，非重叠区域可能更宽；遮挡边界会出现在图像内部，细杆、薄片、斜面也会形成局部空洞。因此应该从当前深度／投影／support 判断可靠性，而不是所有帧都切掉相同宽度的边框。

典型原因及已有应对：

- **中央画布越界**：WideCanvas 增加容量，但仍有限。
- **投射空洞**：离散采样和表面放大造成没有源点落入目标位置；support-aware 返回避免把空区域当真，LocalSkip 提供本眼信息。
- **碰撞和遮挡层混合**：多表面投到同一点；硬深度筛选、PA-W 深度窗、学习 importance、2Slot 是不同取舍，不能视为等价。
- **尺度错配**：H4 投射与 H2 返回使用不同深度样本；同层返回减少这一因素，但不消除所有错误。
- **视角相关反射／透射**：几何对应不代表颜色相同，另一眼可能给出有偏线索。
- **天空／无效几何**：不能伪造可靠投影；单目路径仍有价值。
- **HDR 高亮**：感知／显示域损失可能低估其线性域误差，不能仅看 PSNR 就判断所有区域改善。
- **新轻量头的容量／相位限制**：可能出现过平滑和 2×2 子像素残差，需要宽度／深度消融与最终训练质量评测。

### 17.3 怎么理解各路线的价值

| 研究目标 | 代表方法 | 不应过度推断的内容 |
|---|---|---|
| 获得可靠单目部署参考 | 原生 RT、Mono-FT 原生部署 | 不代表使用双目信息 |
| 不重建中央空间地利用对眼 | WC／FWC | 两眼仍各跑完整主干 |
| 简化显式几何 | DC6 | 不代表网络免费解决大视差与遮挡 |
| 减少重复深层计算 | CenteredTrunk／PA／SCF | 路由与准备也有成本 |
| 修复中央有限覆盖 | WideCanvas | 不能修复所有空洞和视角相关颜色 |
| 保留本眼信息 | PA-V、LocalSkip | 二者成本与回退能力不同 |
| 降低路由开销 | H8／H16 | 不保证精细双目融合质量最好 |
| 继续降低输出尾部成本 | Guided Subpixel | 质量尚需训练后验收 |
| 在固定权重下提速 | 原生式 kernel、布局／调度优化 | 仍需数值和整帧验证，不能只看 MAC |

## 18. 实验状态和源码／记录索引

### 18.1 状态快照

以下状态以 2026-11-05 读取的正式训练结果为依据，排除 smoke、旧备份和废弃调度状态。尤其 PA-on 的旧目录停在 1984 轮，但 recovery 目录已完成 2000，不能只看旧 `status.json` 就判断未完成。

| 方法／实验 | 本次核对到的状态 |
|---|---|
| Mono-FT、PA、compact-C | on/off 最终 2000 轮记录；PA-on 使用恢复完成的结果 |
| High-FT | on/off 最终 2000 轮记录 |
| PA-V／W／VW | 六个 on/off 任务均有 2000 轮 complete 记录 |
| SCF 原 H4→H2 | on/off 2000 轮 complete |
| SCF H4→H2 WideCanvas | on/off 2000 轮 complete |
| SCF H4→H4 WideCanvas | on/off 2000 轮 complete |
| SCF H2→H2 | on/off 2000 轮 complete |
| SCF H1、H8、H16 | 各 reuse-on 有 2000 轮 complete；其他模式查看各自独立目录，不外推 |
| H4 LocalSkip Direct／Residual | on/off 均有 2000 轮 complete |
| H8／H16 LocalSkip-Direct | reuse-on 各 2000 轮 complete |
| SCF-2Slot | reuse-on 2000 轮 complete；其他模式另查独立队列 |
| WC、FWC、DC6 | ReSTIR on/off 各 2000 轮 complete |
| WC／DC6 纯 PT | 各 400 轮 complete；FWC-PT 另有独立完整实验记录 |
| 空间拼接＋隔离带 | 官方固定权重的四组质量／性能测试完成，无新增训练 |
| BRDF wrapper | 固定权重小规模诊断完成，未做去调制重训 |
| StereoFG | 官方仓库独立部署／测速；不属于本项目同任务降噪质量对照 |
| H8 GS32 | 当前正式双卡训练中；速度原型已测，不是最终质量结果 |
| H8 GS64、GS64-32 | 已实现，排在 GS32 后顺序训练；尚无最终质量和适配后的速度 |
| H16 GS32 | 原型、smoke 和测速保留；正式训练已取消 |
| 早期 ABC、exact、fast 等 | 代码／历史身份保留；不声称全部完成当前协议训练 |

状态只说明已核对的训练里程碑；逐样本测试是否完成、采用哪个 attempt、是否通过部署质量门槛，需读对应评价与审计记录。本文不把不同年份／批次／后端的历史指标拼成一个“最终排名”。

### 18.2 仓库内可随 Git 同步的资料

| 内容 | 入口 |
|---|---|
| 早期 ABC、CenteredTrunk、compact、PA | [models.py](../stereo_oidn/models.py)、[原 README](../README.md) |
| PA 消融 | [pa_variants.py](../stereo_oidn/pa_variants.py) |
| SCF、几何约定 | [scf_model.py](../stereo_oidn/scf_model.py)、[scf_geometry.py](../stereo_oidn/scf_geometry.py) |
| 同层 H4、H2、H1 | [H4](../stereo_oidn/scf_h4_model.py)、[H2](../stereo_oidn/scf_h2_model.py)、[H1](../stereo_oidn/scf_h1_model.py) |
| H8、H16 | [H8](../stereo_oidn/scf_h8_model.py)、[H16](../stereo_oidn/scf_h16_model.py) |
| LocalSkip | [H4](../stereo_oidn/scf_h4_localskip_model.py)、[H8](../stereo_oidn/scf_h8_localskip_model.py)、[H16](../stereo_oidn/scf_h16_localskip_model.py) |
| 2Slot | [scf_2slot_model.py](../stereo_oidn/scf_2slot_model.py) |
| WC、DC6 | [warp_concat.py](../stereo_oidn/warp_concat.py)、[direct_concat.py](../stereo_oidn/direct_concat.py) |
| 新输出头 | [scf_guided_subpixel.py](../stereo_oidn/scf_guided_subpixel.py)、[scf_guided_variants.py](../stereo_oidn/scf_guided_variants.py) |
| 原生式后端 | [scf_native_inference.txt](scf_native_inference.txt)、[scf_frontend_inference.txt](scf_frontend_inference.txt) |
| 路由与在线准备 | [scf_routing_inference.txt](scf_routing_inference.txt)、[inference_geometry.txt](inference_geometry.txt)、[inference_preparation.txt](inference_preparation.txt) |
| H16／H2 适配与调度 | [inference_h16.txt](inference_h16.txt)、[inference_h2.txt](inference_h2.txt)、[inference_schedule.txt](inference_schedule.txt) |

`server_models.py` 与早期正式 CLI 的注册集合并不相同；部分新模型通过专门构造器或冻结实验包加载。文档出现某个名称，不表示所有旧 CLI 都已支持它。

### 18.3 服务器实验根目录

以下目录保存配置、冻结代码、日志、状态或评测；不是本文复制的一份模型文件。Git 同步文档不会自动带回这些数据盘产物。

| 方法 | 实验根目录 |
|---|---|
| PA／C／Mono 六模型 | `/data2/syq/stereo-oidn-official-six-20260919` |
| PA-V／W／VW | `/data3/syq/stereo-oidn-pa-ablation-20261007` |
| SCF 原版 on / off | `/data2/syq/stereo-oidn-scf-20261008`；`/data2/syq/stereo-oidn-scf-off-20261012` |
| SCF WideCanvas | `/data2/syq/stereo-oidn-scf-wide-20261018` |
| H4 on / off | `/data2/syq/stereo-oidn-scf-h4-20261020`；`/data2/syq/stereo-oidn-scf-h4-off-20261022` |
| H2 / H1 / H8 | `/data3/syq/stereo-oidn-scf-h2-20261024`；`/data3/syq/stereo-oidn-scf-h1-20261027`；`/data3/syq/stereo-oidn-scf-h8-20261028` |
| H16 | `/data2/syq/stereo-oidn-scf-h16-20261102` |
| H4 LocalSkip on / off | `/data2/syq/stereo-oidn-scf-h4-localskip-20261028`；`/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030` |
| H8 / H16 LocalSkip | `/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101`；`/data2/syq/stereo-oidn-scf-h16-localskip-direct-20261103` |
| 2Slot | `/data3/syq/stereo-oidn-scf-2slot-20261027` |
| 补充 reuse-off 队列 | `/data2/syq/stereo-oidn-missing-off-20261101` |
| WC / FWC / DC6 | `/data2/syq/stereo-oidn-warp-concat-20261010`；`/data3/syq/stereo-oidn-forward-warp-concat-20261015`；`/data2/syq/stereo-oidn-dc6-20261012` |
| High-FT on / off | `/data2/syq/stereo-oidn-high-ft-20261021`；`/data2/syq/stereo-oidn-high-ft-off-20261022` |
| 新头速度原型／RT Fast | `/data3/syq/stereo-oidn-guided-subpixel-20261105`；`/data3/syq/stereo-oidn-rt-fast-20261105` |
| H8 GS32 正式训练 | `/data3/syq/stereo-oidn-guided-training-20261105/h8` |
| 三个 H8 新头最终顺序计划 | `/data3/syq/stereo-oidn-guided-h8-ablation-20261105/plan.json` |

最新三个 H8 新头的共同父模型为 H8 LocalSkip-Direct／reuse-on 的 epoch-2000，父权重 SHA-256：`67702b844fed0b484cf867fbf0c6d2bae4c2fe431dcd57a90f35478e76a8b8b7`。训练环境为 `/data3/syq/mono-oidn-official-20260918/env/bin/python`；这不代表所有历史运行都自动使用相同环境。

### 18.4 重现实验时最小检查单

1. 明确模型身份：尺度、WideCanvas 尺寸、LocalSkip Direct/Residual、输出头、reuse 模式。
2. 保存实际 import 路径、冻结源码／工作区 diff 和模型配置，不只记 Git HEAD。
3. 区分官方初始化、继承父模型权重和完整训练状态 resume；检查 checkpoint 哈希。
4. 对上数据清单／渲染版本、姿态／seed、reference、曝光、PU、损失和显示变换。
5. 重新做前向、反向、参数更新、恢复检查；被跳过的测试不算通过。
6. 性能前确认 GPU 并发状态，使用相同输入／相机及相同统计口径；质量不与性能计时混跑。
7. 优化前后保留逐眼质量和 geometry/support 检查；任何失败样本单独记录。
8. 整帧时间实际测量，内部 profiling 单独报告，不用各阶段中位数拼出“实测整帧”。

本文的主结论不是“某一路必然最好”，而是把三件事拆开研究：**双目信息在哪里融合、本眼信息如何保留、同一数学计算如何更快执行**。WideCanvas／LocalSkip 主要解决信息可达性，H8／H16 调整共享粒度，Guided Subpixel 则直接改变最昂贵输出阶段的计算量；它们的质量和速度收益必须分别由匹配实验确认。
