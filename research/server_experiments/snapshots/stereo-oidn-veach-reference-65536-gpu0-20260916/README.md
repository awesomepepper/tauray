# Veach-ajar 剩余14状态 / 65536 SPP / GPU0

范围：p00–p15，排除已通过65536-SPP试补采验收的p06、p07。其余14状态，每状态2个独立reference分支，每分支左右眼1680×1760，共28次新增渲染。

## 采样与合并

这些状态目前只有16384 SPP，而不是32768 SPP。本次每条新增49152 SPP（64 SPP × 768帧，其中warmup=767、输出1帧），与旧16384按 **1:3** 加权得到65536 SPP。

这是参考图均值的加权合并，不是两份图简单平均；不是双眼或两个分支的SPP总和。已对不等权合并做确定性自测，完整streams和种子记录在每分支complete.json中。

复用原冻结MASK renderer、PT uniform-random、原始场景/光照、point film、depth8、replay frame16和原TAA参数。未使用breakfast的GGX、采样器或光源概率实验候选。两条reference独立新种子，检查不与既有流及并行living任务种子冲突。

## 设备与输出

- 只用物理GPU0：`GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6`，PCI D5:00.0。
- GPU1的living-room补采完全独立，本脚本不修改或停止它。
- Python：`/data2/syq/envs/stereo-oidn/bin/python`。
- 本任务放在 `/data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916`，避免继续占用正在下降的data3可用空间。仅只读引用data3中的脚本/先前试采结果。
- 约8GB新增存储，预计6.5–8小时，实际以日志为准。独立持久tmux会话，断开连接不停止。

## 验收与保护

- 启动前验证512文件冻结清单、原配置/采集清单哈希、原reference文件哈希、14状态原始指标复现及不等权合并自测。
- 真实分辨率GPU0的64-SPP smoke检查左右眼有限非负，并启用Vulkan validation；smoke不计入正式采样量。
- 每状态自动验收：PSNR-asinh≥50 dB且p99 relative half-difference≤0.02；另记录固定基线尺度的区域指标。阈值不放宽，未通过也不自动继续增SPP。
- 阶段间剩余空间低于25GiB不启动下一阶段；渲染中每5秒检查本任务ROOT所在盘，低于20GiB停止本任务子进程；单分支最长1小时。完成产物保留，不自动删除任何数据。
- 原reference不覆盖；不移动场景split，不发布NPZ，不训练，不扩大到其他场景。最终结果同时核验此前通过的p06、p07文件，汇总全部16状态是否通过。

## 启动命令与追踪

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data2/syq/envs/stereo-oidn/bin/python -B -u /data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916/collect.py prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data2/syq/envs/stereo-oidn/bin/python -B -u /data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916/collect.py smoke
tmux new-session -d -s veach-ref65536-gpu0-20260916-full -c /data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916 /bin/bash /data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916/launch.sh
```

主记录：plan.json、status.json、pipeline.log、results.partial.json、results.json。每个分支保留command.json、render.log、execution.json、complete.json。
