import csv,json,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
METHODS=['Noisy','Official-RT','Official-Weights','PA','C']
METRICS=['rmse','psnr','pu_ms_ssim','residual_bce_safe','mae','mse','pu_l1']
def writecsv(name,rows):
 with (ROOT/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def average(rows):return {k:float(np.mean([x[k] for x in rows])) for k in METRICS}
def run():
 assert (ROOT/'quality-complete.json').exists()
 rows=json.loads((ROOT/'quality.json').read_text());assert len(rows)==960
 lookup={(r['method'],r['id']):r for r in rows};assert len(lookup)==960
 assert all(math.isfinite(r[k]) for r in rows for k in METRICS)
 scenes=sorted({r['scene'] for r in rows});assert len(scenes)==3
 per_scene=[];summary=[]
 for reuse in ['off','on','all']:
  for method in METHODS:
   all_scene=[]
   for scene in scenes:
    group=[r for r in rows if r['method']==method and r['scene']==scene and (reuse=='all' or r['reuse']==reuse)]
    assert len(group)==(64 if reuse=='all' else 32)
    values=average(group);all_scene.append(values);per_scene.append({'reuse':reuse,'method':method,'scene':scene,'pairs':len(group),**values})
   summary.append({'reuse':reuse,'method':method,'pairs':192 if reuse=='all' else 96,**average(all_scene)})
 writecsv('quality-per-pair.csv',rows);writecsv('quality-per-scene.csv',per_scene);writecsv('quality-summary.csv',summary)
 differences=[]
 for baseline in ['Official-RT','Official-Weights']:
  for name in ['PA','C']:
   for reuse in ['off','on','all']:
    cur=next(r for r in summary if r['method']==name and r['reuse']==reuse);base=next(r for r in summary if r['method']==baseline and r['reuse']==reuse)
    differences.append({'method':name,'baseline':baseline,'reuse':reuse,'psnr_delta_db':cur['psnr']-base['psnr'],'rmse_change_percent':100*(cur['rmse']/base['rmse']-1),'ssim_delta':cur['pu_ms_ssim']-base['pu_ms_ssim'],'bce_change_percent':100*(cur['residual_bce_safe']/base['residual_bce_safe']-1)})
 writecsv('quality-comparisons.csv',differences)
 perf=[]
 for method in METHODS[1:]:
  data=json.loads((ROOT/('performance-'+method+'.json')).read_text());assert data['complete'] and len(data['samples'])==12
  for reuse in ['off','on','all']:
   subset=[r for r in data['samples'] if reuse=='all' or r['reuse']==reuse]
   r={'method':method,'reuse':reuse,'pairs':len(subset),'repeats_per_pair':20}
   for mode in ['resident','host']:
    values=[t for s in subset for t in s[mode+'_ms']];assert len(values)==len(subset)*20
    r[mode+'_median_ms']=float(np.median(values));r[mode+'_p95_ms']=float(np.percentile(values,95));r[mode+'_mean_ms']=float(np.mean(values))
   r['stereo_pairs_per_second']=1000/r['resident_median_ms'];r['sampled_gpu_peak_mib']=data['memory']['sampled_peak_mib'];r['parameters']=data['backend'].get('parameters','native builtin')
   perf.append(r)
 writecsv('performance-summary.csv',perf)
 backend=json.loads((ROOT/'quality-backends.json').read_text())
 text=['# PA / C 与两个官方 OIDN 基线：本轮最终评测','',
 '两项正式训练各完成 40 轮。PA：2026-09-17 00:38:04 UTC；C：02:34:35 UTC。主结果使用验证集选出的 best，不使用测试集重新选模。',
 f"PA best 为第 {backend['PA']['epoch_zero_based']+1} 轮；C best 为第 {backend['C']['epoch_zero_based']+1} 轮。",'',
 '## 结论','',
 '本轮 best PA/C 在两个 reuse 输入域以及三个测试场景上，平均 HDR PSNR 和 PU2 MS-SSIM 均未超过 Official-Weights 或 Official-RT。训练完成并不等于达到了替换官方模型的质量门槛。',
 'PA/C 虽然比 noisy 输入有更高的结构指标，但整体 HDR RMSE 更大；质量评价不能仅看平滑程度或 SSIM。此结论针对当前 best checkpoint 和当前测试集，不代表所有训练策略或优化部署后的架构极限。','',
 '## 范围与定义','',
 '- 测试场景 bathroom2、kitchen、living-room，各 16 个姿态、两个种子、reuse-on/off，共 192 组双目、384 张单眼图；每眼 1680×1760。没有重新训练、改划分或改 reference。',
 '- Official-RT：OIDN 2.5.1 原生 CUDA RT，High、HDR、cleanAux、srgb=false、内置官方权重，inputScale 使用默认自动计算。两眼独立滤波，顺序执行。',
 '- Official-Weights：未训练的项目 Mono，载入官方 Balanced rt_hdr_calb_cnrm.tza，沿用项目 PU2 预处理和线性 HDR 解码。',
 '- PA/C/Official-Weights：正式训练冻结代码的 PyTorch FP32 eager 实现，AMP/TF32 关闭。Official-RT 为官方优化后端及内部精度；它与 Official-Weights 的权重、曝光处理和执行后端不同，不预设数值相等。',
 '- 原始数据为修正后 Stereo ReSTIR PT v2.1 输入；off 仅关闭跨眼复用，时间/空间复用仍开启。这里不把 off 当成普通 PT，也不冒充重新训练 on/off 四格矩阵。',
 '- PSNR：线性 HDR，逐双目样本峰值 max(1,max(abs(reference)))；RMSE 为逐样本 RMSE 的均值，不是先合并所有像素再开方。先对每场景求均值，再等权平均三个场景。',
 '- MS-SSIM：PU2 编码后截到 [0,1]，项目局部 7×7、五尺度实现，并非标准 11×11 实现。另报不裁剪线性 HDR 的 RMSE/PSNR，避免仅由结构指标判断质量。',
 '- 双目误差：有效且 stereo-safe 对应点上的左右眼残差 L1，越低越好。',
 '- 每个样本所读取的 NPZ 档案经过 SHA256 校验；模型/数据清单/权重/源码身份保存在 plan.json，checkpoint 为本目录快照。','',
 '## 完整测试集质量','',
 '| reuse | 方法 | 平均 HDR RMSE ↓ | 平均 HDR PSNR dB ↑ | PU2 MS-SSIM ↑ | 双目残差 L1 ↓ |',
 '|---|---|---:|---:|---:|---:|']
 for r in summary:
  text.append(f"| {r['reuse']} | {r['method']} | {r['rmse']:.6f} | {r['psnr']:.3f} | {r['pu_ms_ssim']:.6f} | {r['residual_bce_safe']:.6f} |")
 text+=['','## 按场景：on/off 合并','', '| 场景 | 方法 | HDR RMSE ↓ | HDR PSNR dB ↑ | PU2 MS-SSIM ↑ |','|---|---|---:|---:|---:|']
 for scene in scenes:
  for r in per_scene:
   if r['scene']==scene and r['reuse']=='all':text.append(f"| {scene} | {r['method']} | {r['rmse']:.6f} | {r['psnr']:.3f} | {r['pu_ms_ssim']:.6f} |")
 text+=['','## 性能','',
 'RTX A6000 物理 GPU1，每次仅一个方法进程；每组处理完整双目输入。选取三个测试场景 p00/p08、seed330001、reuse-on/off 共 12 组，每组预热 5 次、正式 20 次，汇总 240 次。',
 'Resident：输入已在 GPU，包含特征标准化、完整模型前向、几何金字塔及 HDR 解码；不包含原始 CPU NPZ 几何生成。Host：另外包含布局转换、上传、下载；不包含磁盘读取、模型加载或首次编译。所有调用同步计时。',
 '不同 GPU 上的质量评测可能同期执行，属于共享服务器实测，不是严格整机独占硬件基准。模型未导出到优化部署引擎，不能把 eager 与原生 RT 的差距全部归因于网络架构。',
 '显存为独立方法进程期间每 5ms 采样的整卡 NVML 峰值，含上下文/工作区/缓存；不是精确 allocator 峰值。','',
 '| 方法 | Resident 中位 / P95 ms/双目 | Host 中位 / P95 ms/双目 | 双目对/秒 | 采样峰值 MiB |','|---|---:|---:|---:|---:|']
 for r in perf:
  if r['reuse']=='all':text.append(f"| {r['method']} | {r['resident_median_ms']:.2f} / {r['resident_p95_ms']:.2f} | {r['host_median_ms']:.2f} / {r['host_p95_ms']:.2f} | {r['stereo_pairs_per_second']:.2f} | {r['sampled_gpu_peak_mib']:.0f} |")
 text+=['','## 相对官方的差异','', '| 方法 | 基线 | reuse | PSNR 差 dB | RMSE 变化 | MS-SSIM 差 |','|---|---|---|---:|---:|---:|']
 for r in differences:text.append(f"| {r['method']} | {r['baseline']} | {r['reuse']} | {r['psnr_delta_db']:+.3f} | {r['rmse_change_percent']:+.1f}% | {r['ssim_delta']:+.6f} |")
 text+=['','## 限制与复现','',
 '- 当前结论针对这三个测试场景和本轮单训练种子，不能外推为所有场景、所有随机种子或架构极限。',
 '- 质量逐样本、逐场景及汇总 CSV 保存在本目录；原始性能重复计时保存在 performance-*.json。',
 '- evaluate.py 为执行脚本，report.py 为聚合脚本；run-commands.txt 记录启动命令。CPU/GPU MS-SSIM 首样本对照见 cpu-gpu-metric-parity.json。',
 '- native official 基线定义追溯至用户指定线程关联的 residual_test_report.py / residual_test_benchmark.py，不把旧实验成绩搬入本次表格。','']
 (ROOT/'REPORT.md').write_text('\n'.join(text))
 (ROOT/'report-complete.json').write_text(json.dumps({'quality_rows':len(rows),'performance_methods':4,'test_pairs':192,'summary_sha256':hashlib.sha256((ROOT/'quality-summary.csv').read_bytes()).hexdigest()},indent=2)+'\n')
 print('\n'.join(text))
if __name__=='__main__':run()
