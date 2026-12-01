# 指定模型：训练＋实时渲染测试迁移包（2026-11-11）

## 严格模型范围

H2、H4、H4 LocalSkip Direct／Residual、H8、H8 LocalSkip、H16、
H16 LocalSkip、Mono-FT、High-FT、official weights、官方 OIDN RT API。
H4 在本包中指 SCF H4→H4；各 SCF 使用原实验的 WideCanvas／几何设置。
只纳入实际存在的 reuse-on/off 权重，具体见 `inventory.json.models`。
官方 RT 的 Fast／Balanced／High 由原生 OIDN 运行库提供，不是额外训练模型。

| 模型 | 已纳入权重 |
| --- | --- |
| H2、H4、H4 LocalSkip Direct、H4 LocalSkip Residual、H8 | reuse-on / reuse-off |
| H8 LocalSkip Direct、H16、H16 LocalSkip Direct | reuse-on |
| Mono-FT、High-FT | reuse-on / reuse-off |

以上共 17 份第 2000 轮训练结果。15 份还包含完整训练状态；Mono-FT on/off
仅纳入最终模型权重，不承诺从它们精确恢复优化器、调度器和随机数状态。
它们仍可用于推理或作为后续微调的初始化。CPU 严格加载结果见
`cpu-model-validation.json`，这不等于 4090 GPU 正确性／性能验收。

不归档 PA/C、H1、2Slot、coarse_refine、五种轻量输出头的独立模型权重或任务。
原 Git 历史、共用模型定义／官方训练源码仍保持完整，不能为了裁包破坏依赖。
本包不是整个服务器备份，也不包含所有历史实验的资产。

## 包内内容与边界

* `code.bundle`：主仓库及本次源码、配置、迁移工具提交。
* `submodules/*.bundle`：仓库 Git 子模块的离线副本。
* `*.tar.zst`：分组资源包，每包独立解压，可分别断点续传。
* `SHA256SUMS`：传输文件校验；Git 内 `inventory.json` 提供逐文件哈希。
* `sources/`：冻结实验源码、配置、实际构建记录和历史报告，可追溯但不是即用部署。
* `native_sources/`：与历史 `.so` 哈希匹配的精确构建源码。

有效数据包括六个训练场景、kitchen 测试场景，reuse-on/off 各 192 对训练样本、
32 对 kitchen 测试样本及三组各 24 对训练场景抽查样本。包含清单实际引用的
NPZ noisy/辅助输入、reference、几何归档，以及原训练读取的 PU 缓存和 SCF 几何缓存。
不加入旧错误数据、完整历史 RAW EXR 树或所有历史 checkpoint。
用现有缓存训练不需要旧 RAW 树；若要重建几何或重新生成数据，可利用场景与渲染器
重新生成，但不声称本包包含每次历史采集的逐文件原始记录。

实时链路包括渲染器源码、七场景资产、回放相机、Vulkan AOV、CUDA 外部显存 FD
导入、逐帧相机消息、在线准备、降噪、逆变换与写回、真实整帧计时。
这是当前 headless 在线链路，不等于已实现交互式 GUI 产品集成。

**4090/SM89 适配延后处理。** 当前 GPU 架构检查、部分编译目标、设备 UUID、
原服务器绝对路径都仍需在目标机配置并验收。旧 `.so` 和旧渲染器二进制只作为
历史参照，不应直接作为已经验证的 4090 后端。不要盲目启动旧定时任务或控制器。

## 传输

在新服务器的数据盘上操作，替换实际 SSH 地址、端口与路径：

```bash
rsync -avP -e 'ssh -p <PORT>' \
  syq@<OLD_SERVER>:/data3/syq/transfer/stereo-oidn-selected-training-live-20261111/ \
  <NEW_DATA_DISK>/stereo-oidn-migration/

cd <NEW_DATA_DISK>/stereo-oidn-migration
sha256sum -c SHA256SUMS
git clone -b codex/stereo-oidn-rig-replay-data code.bundle repo
git -C repo switch -c migration/rtx4090
mkdir resources
for archive in ./*.tar.zst; do
  tar --zstd -xf "$archive" -C resources --no-same-owner
done
python3 repo/tools/package_training_migration.py verify resources
```

资源全部解压到 `resources/assets/data1/...` 等相对目录，不会覆盖系统 `/data1`、
`/data2`、`/data3`。不要在 `/` 下解包。重复 rsync 可以续传，不要加 `--delete`。
先看 RELEASE.json 的总大小，预留压缩包＋解压资源＋构建缓存／后续训练输出空间。

在线拉取子模块：`git -C repo submodule update --init --recursive`。
离线安装子模块：从迁移目录运行
`python3 repo/tools/install_migration_submodules.py .`。
安装器校验 Gitlink 与 bundle，不覆盖已有脏子模块，并恢复正常 upstream URL。

## 路径迁移和后续版本管理

新环境请重建，不复制旧虚拟环境。`environment-freeze.txt`、`host-build.json`
记录 Python 包与原系统依赖；涉及本机路径的条目不能机械原样安装。
原训练环境是 Python 3.12；迁移包校验／解包辅助工具兼容系统 Python 3.10。
新服务器还须验证 Vulkan 光追、CUDA、外部显存共享及足够显存。

可以将冻结源文件导出为 Git 内可编辑的部署副本：

```bash
python3 repo/tools/package_training_migration.py export \
  "$PWD/resources" "$PWD/repo/research/deployments/rtx4090" \
  --python <NEW_ENV_ABSOLUTE_PATH>/bin/python
```

该操作仅重定位文本路径、建立资源链接，**不执行任何训练／测试**。资源链接由
生成的 `.gitignore` 排除；代码／配置为普通文件，可以提交并同步回本地。
`relocation-report.json` 明确列出未解决项。历史审计哈希有冲突时，参照
`historical-audit-conflicts.json`；不能删除校验或静默重签旧批准文件来绕过它。
保留原始快照和哈希，另行记录迁移改动及新机器验收。

特别不要未经审查运行旧 `run.py`、`coordinator.py`、`supervisor.py`、`watch.py`，
它们可能暂停或恢复旧训练任务。目标机应建立独立输出路径和只控制本机任务的新入口。

单张 4090 训练时重新设置 world size／梯度累积以保持全局 batch；验证显存和
完整优化器状态恢复。DDP 卡数变化不能宣称逐位一致续训。
完整训练状态 `.pth` 内嵌的配置／checkpoint 绝对路径不会被文本导出工具改写。
续训时需要另存迁移副本并审查恢复逻辑，记录路径／world size 的变化，校验模型
及优化器张量保持一致；不要覆盖原始状态或直接绕过配置一致性断言。

bundle 是初始化快照，不是可写 Git 服务。推荐私有 Git 远端：

```bash
git -C repo remote rename origin bootstrap-bundle
git -C repo remote add origin <YOUR_PRIVATE_GIT_URL>
# 修改、验收并提交代码后：
git -C repo push -u origin migration/rtx4090
```

本地电脑正常 fetch/pull 该分支即可。也可通过 SSH 直接 fetch 新服务器仓库，
不强制使用托管平台。大型资源只传一次，后续 checkpoint／结果单独同步并记录哈希。
