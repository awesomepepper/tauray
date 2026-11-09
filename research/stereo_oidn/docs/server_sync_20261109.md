# 服务器代码同步与复现边界（2026-11-09）

**Git 源码快照不等于训练／测试的完整运行包。** 本次提交保存仓库内已有模型、
推理适配器、CUDA 源码、构建工具、测试与文档；不会把仓库外的整个实验目录、
数据、checkpoint、Python 环境或编译产物自动纳入 Git。

## 最近五个 H8 输出头实验

全部继承已训练的 H8 LocalSkip-Direct 主干，各自初始化新头并全网训练。
精确复现需保留所选实验的配置、冻结代码、初始化记录、数据清单与哈希。

| 内容 | 当前服务器位置 |
|---|---|
| 原 H8 LocalSkip-Direct、父权重与几何索引 | `/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101/on` |
| `100→32→12` 训练运行目录 | `/data3/syq/stereo-oidn-guided-training-20261105` |
| hybrid16、full32 训练运行目录 | `/data3/syq/stereo-oidn-h8-reconstruction-20261106` |
| wide64、deep64-32 训练运行目录 | `/data3/syq/stereo-oidn-guided-h8-ablation-20261105` |
| 最新五头速度测试、专用优化头与汇总 | `/data3/syq/stereo-oidn-h8-heads-speed-20261109` |
| deep64-32 最终四组质量评测 | `/data3/syq/stereo-oidn-h8-deep64-32-final-evaluation-20261109` |

上述路径是定位入口，不是完整依赖闭包。运行目录中的 `common.py` 等继续引用父实验、
官方训练代码、几何缓存、旧评测模块、渲染桥接与原生库。必须递归核对配置及脚本引用，
不能只复制一个入口脚本。

特别是最新计时目录的 `tails.py`、`experiment.py`、`worker.py`、`run.py` 和冻结的
`code/` 不属于本仓库。本次 Git 提交不意味着这些完整计时实现已经迁入通用入口。
仓库中的 GS32 推理适配器也不能自动代替其他四个头的专用优化实现。

## 按用途准备额外文件

* 只查看／修改网络：Git 源码即可；运行单元测试还需 Python 依赖，部分初始化测试
  需要官方 `.tza` 权重，部分 GPU 测试需要编译库。跳过这些测试不表示验收通过。
* 已训练模型离线推理：匹配架构的最终 checkpoint、模型配置、预处理／曝光参数，
  noisy RGB、albedo、normal 及 SCF 所需深度、相机、可见性／几何输入。
* 重现质量表：再加相同 reference、四组样本清单、几何索引及它们引用的实际文件，
  使用相同官方 PU、色调映射、PSNR／SSIM 实现与聚合方式。
* 从头复现这批输出头训练：再加完整训练数据、已训练的父主干 checkpoint、冻结训练
  脚本与配置、官方 OIDN 训练依赖。不能只给官方权重就声称复现了这批父主干微调实验。
* 断点续训：使用完整训练状态（optimizer、scheduler、scaler、各 rank RNG 等），
  不只是推理用模型权重；还需保持相应 batch、DDP 与数据协议。
* 实测整帧性能：再加场景资产、回放／渲染配置、编译的渲染器、桥接程序、原生 OIDN、
  CUDA／CUTLASS 等依赖及匹配的优化库；必须重新做本机正确性与性能校验。

服务器当前 Python 为 `/data3/syq/mono-oidn-official-20260918/env/bin/python`，
Python 3.12、PyTorch 2.8.0+cu126。不要直接复制整个虚拟环境当成可迁移安装包。
历史 README／Windows 锁文件不是这批 Linux 实验的完整环境约束。
原生优化以 Linux、RTX A6000／SM86 为已验证目标，其他 GPU／Windows 不保证直接可用。
`tools/build_scf_*.py` 提供部分构建入口，所需 CUTLASS 和 CUDA 工具链仍须另行准备。

迁移后应更新绝对路径，并保留原始配置作为追溯记录。对于路径参与哈希／源码审计的
运行脚本，需要显式生成迁移记录，不能简单删除校验或沿用不再匹配的批准文件。

## Git 传输

服务器分支为 `codex/stereo-oidn-rig-replay-data`。当前 `origin` 是服务器本地的
`/data2/syq/transfer/tauray-source.bundle`，不是远程托管仓库。
本地 commit 不会更新这个旧 bundle，也不会自动出现在另一台电脑的 origin。
可通过 SSH 从服务器仓库 fetch，或另行创建新的 bundle 后传回本机；两者均不包含
仓库外实验文件。还需获取 Git 子模块：`git submodule update --init --recursive`。
