"""Render measured results, clearly marking reused comparison measurements."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda name:json.loads((P/name).read_text())
s=read('summary.json');assert s['complete']
p=read('performance.json');isolation=read('isolation.json')
labels={'kitchen':'未见场景 kitchen','oldnoise':'训练场景：旧姿态＋旧噪声',
        'newnoise':'训练场景：旧姿态＋新噪声','newpose':'训练场景：新姿态＋新噪声'}
lines=['# 官方 OIDN 双眼拼接＋隔离带实验', '',
       '本次未训练新模型；使用官方 Balanced RT HDR clean-albedo/normal 权重与原版 PyTorch UNet，不是原生 OIDN RT API。', '',
       '双眼各 1680×1760，横向拼接为 3616×1760，中间 256 像素在预处理后的 9 个通道全部填零。曝光保持与之前测试一致：由 noisy 逐眼估计，再取几何平均共享；不在拼接图上重新估计。', '',
       '四类数据与之前 PA 测试完全相同，reuse-off/on 独立统计。Kitchen 每组 32 对；其余每组 24 对，共 208 对／416 眼。不重新渲染、不改变训练数据或 checkpoint。', '',
       '指标为逐眼 HDR RMSE 平均、官方 Hable＋sRGB（显示曝光 1）的 PSNR／SSIM；全图、不加 mask。', '',
       '官方 batch2 与隔离拼接本次重测；Noisy、Mono-FT、PA、C 引用同一批样本及已完成的第 2000 轮评测。新旧官方 baseline 逐样本数值一致性已检查。', '',
       '## 四种情况的质量', '']
for layer,label in labels.items():
    lines += ['### '+label,'','| Reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |',
              '|---|---|---:|---:|---:|']
    for mode in ['off','on']:
        r=s['results'][f'{layer}-{mode}']
        methods=[('Noisy',r['prior']['noisy']),('官方权重／独立 batch2',r['fresh']['batch2']),
                 ('官方权重／拼接＋256 隔离',r['fresh']['gap256']),
                 ('Mono-FT',r['prior'][f'mono-ft-{mode}']),('PA',r['prior'][f'pa-{mode}']),('C',r['prior'][f'c-{mode}'])]
        for name,v in methods:
            lines.append(f"| {mode} | {name} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
    lines.append('')
lines += ['## 接缝邻近区域（左眼右侧／右眼左侧各 128 列）','','| 数据 | Reuse | 独立 PSNR | 隔离拼接 PSNR | ΔPSNR | 独立 SSIM | 隔离拼接 SSIM |','|---|---|---:|---:|---:|---:|---:|']
for key,r in s['results'].items():
    a,b=r['fresh']['batch2'],r['fresh']['gap256'];layer,mode=key.rsplit('-',1)
    lines.append(f"| {labels[layer]} | {mode} | {a['inner_edge_psnr']:.4f} | {b['inner_edge_psnr']:.4f} | {b['inner_edge_psnr']-a['inner_edge_psnr']:+.4f} | {a['inner_edge_ssim']:.6f} | {b['inner_edge_ssim']:.6f} |")
lines += ['', '## 性能', '', 'RTX A6000，FP16 eager；同一真实训练样本，3 次预热、15 次重复，中位数。计入 GPU 上拼接、网络、拆分和逆 PU；不含磁盘读取、曝光估计、指标计算，也不是端到端部署或原生 RT API 测速。', '',
          '| 方法 | ms／双眼 | 峰值分配 MiB | 推理新增峰值 MiB |','|---|---:|---:|---:|']
for name,v in p.items():lines.append(f"| {name} | {v['median_ms']:.3f} | {v['peak_allocated_mib']:.1f} | {v['peak_extra_mib']:.1f} |")
lines += ['', '## 隔离与边界验证', '',
          '- 按官方网络计算，最深路径横向依赖最远到左右各 94 像素；256 像素间隙大于这个范围，并保持 16 像素池化对齐。',
          '- 固定曝光，替换另一眼为零：256／512 隔离方案本眼 PU 输出最大变化均为 0。无隔离左／右眼变化分别为 '+str(isolation['isolation']['gap0'])+'。',
          f"- 256 与 512 的最大 PU 输出差为 {isolation['gap256_vs512_max_pu']:.8f}，为 FP16 数值级差异，不能把它解释为仍有跨眼传播。",
          f"- 256 隔离与独立处理最大 PU 差 {isolation['gap256_vs_batch2_max_pu']:.8f}；避开内侧 128 列后最大差 {isolation['beyond_inner128_max_pu']:.8f}（以上扰动／差异验证采用一个预先指定训练样本）。",
          '- 因此隔离确实阻断另一眼，但输入零带不能复制每层独立 padding；仍须看边界质量，不能声称与独立推理完全等价。', '',
          '## 审计', '', f"新旧官方 baseline 最大逐眼差：`{s['max_prior_discrepancy']}`。", '',
          '脚本、官方权重／代码／数据清单哈希、Python／GPU 信息见 protocol.json；逐样本指标见 samples.jsonl；完整机器可读结果见 summary.json、summary.csv。']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
