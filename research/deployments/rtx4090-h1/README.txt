SCF H1→H1 / reuse-on / epoch 2000 / RTX 4090

原始补传目录（不修改）：
  /ssd7/syq/stereo-oidn-migration/addons/scf-h1-20261027
原始代码、配置与审计快照：
  repo/research/migrations/scf_h1_20261111
可编辑部署：
  repo/research/deployments/rtx4090-h1
验收、独立训练 smoke 与重定位状态：
  outputs/h1-acceptance

在 /ssd7/syq/stereo-oidn-migration 中执行：
  source repo/tools/rtx4090_env.sh
  export CUDA_VISIBLE_DEVICES=GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad

每次选择新的输出目录，避免覆盖已验收结果。
原始 PyTorch 两样本质量检查：
  python repo/tools/accept_rtx4090_h1.py --mode quality --output "$PWD/outputs/h1-quality-new"
一次优化器更新的独立训练 smoke（8 次单样本累积，非正式续训）：
  python repo/tools/accept_rtx4090_h1.py --mode train-smoke --output "$PWD/outputs/h1-smoke-new"
完整状态的独立单 GPU 重定位副本：
  python repo/tools/accept_rtx4090_h1.py --mode relocate-state --output "$PWD/outputs/h1-state-new"
kitchen p00 实时渲染、质量门槛与分阶段计时：
  python repo/tools/benchmark_rtx4090_h1.py --output "$PWD/outputs/h1-live-new"
  python repo/tools/report_rtx4090_performance.py "$PWD/outputs/h1-live-new"

训练状态已到 epoch 2000，原 OneCycle 调度已结束。重定位副本保留全部张量、
Adam、调度器、AMP 与两 rank 的 RNG 状态；world_size=1 不表示逐位等价续训。
本目录的 single-gpu-config.json 已进入 Git，与重定位副本内 config 精确一致。
延长训练需要另行明确训练计划。
训练 smoke 从最终权重和原 Adam 状态开始，以独立 LR=1e-6、AMP 初始 scale=32
验证反传、更新和保存恢复，不推进或改写原完整训练状态。

workflow.py、prepare.py、on/train.py、on/evaluate.py 是重定位的历史来源，
不作为当前部署启动入口。使用以上有界入口；未安装旧队列或定时任务。
审计使用原始 approved.json、原始文件 SHA 和确定性的路径重定位；不改旧签名。
冻结配置与实际运行配置仅 execution/gpu_uuid 不同，二者均保留，实际配置还与
最终 checkpoint 所属 attempt/config.json 严格比较。

已补传的 H1 几何缓存按 geometry-index.json 与 ready.json 校验，几何 scale=1。
主迁移包的训练/测试数据、官方 TZA 和场景直接复用，无重新下载或批量生成。
几何重建依赖旧 stereo-oidn-scf-wide-20261018/prepare.py、其 records/raw_depth
实现、原始 capture manifest、左右眼 RAW 深度以及 geometry archive 可见性。
16 个历史新噪声 capture manifest 不在主包内，具体记录在 migration.json 的
verification.unavailable_capture_provenance。未声称重建依赖完整，未运行重建脚本。

实时路径每帧使用当前全分辨率 depth、flat_normal、material、key 和相机生成
scale=1 几何；原 H1 缓存只在质量检查中作为独立参照。没有上采样 H2 映射。
网络维持原 H1 图：32 通道全分辨率 splat、单个中心深层网络、中心上采样至 H
后再 gather、每眼 9 通道原始 skip 与原始尾部卷积。单独构建 SM89 scale=1
可见性/几何准备；保留 FP32 几何运算。channels-last 卷积布局候选质量通过，
但独立前向 157.64 ms 对原始 156.72 ms 未显示收益，因此默认仍为原始 NCHW。
诊断候选可通过 benchmark_rtx4090_h1.py --channels-last 单独复现。
输出恢复连续布局的耗时单列 network.output_layout，不隐藏到测量之外。

计时：1680×1760/眼、双目、reuse-on，保留 temporal reuse。
16 warmup + 80 无 profiler 整帧计时 + 16 CUDA Event 阶段帧 + 4 CUPTI 帧。
center_trunk 是中心 H2→H16→H2，gather 包含中心 H 上采样，双眼阶段相加。
CUPTI GPU busy、CUDA Event 和整帧墙钟口径分别输出，不能相互当作同一种耗时。
仅 kitchen p00 验收，不代表全量评测，也未验证多 GPU 续训。
