import json,hashlib,csv,math,datetime
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-final-eval-20260917-12SSAJ')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert (ROOT/'report-complete.json').exists()
plan=json.loads((ROOT/'plan.json').read_text());oldplan=json.loads((OLD/'plan.json').read_text())
for key in ['dataset','weight','library','code']:assert plan[key]==oldplan[key],key
assert sha(ROOT/'evaluate.py')==plan['script']['sha256']
for rec in plan['checkpoints'].values():assert sha(rec['path'])==rec['sha256']
backends=json.loads((ROOT/'quality-backends.json').read_text())
assert backends['PA']['epoch_zero_based']==backends['C']['epoch_zero_based']==39
new=json.loads((ROOT/'quality.json').read_text());old=json.loads((OLD/'quality.json').read_text())
oldmap={(x['method'],x['id']):x for x in old};newmap={(x['method'],x['id']):x for x in new}
assert len(new)==len(newmap)==960 and newmap.keys()==oldmap.keys()
metrics=['mse','rmse','mae','psnr','pu_ms_ssim','pu_l1','residual_bce_safe']
assert all(math.isfinite(x[k]) for x in new for k in metrics)
baseline_diff={m:{k:max(abs(x[k]-oldmap[(m,x['id'])][k]) for x in new if x['method']==m) for k in metrics} for m in ['Noisy','Official-RT','Official-Weights']}
for values in baseline_diff.values():assert max(values.values())<1e-5,values
oldsum=list(csv.DictReader((OLD/'quality-summary.csv').open()));newsum=list(csv.DictReader((ROOT/'quality-summary.csv').open()))
rows=[]
for method in ['PA','C']:
 for reuse in ['off','on','all']:
  a=next(x for x in oldsum if x['method']==method and x['reuse']==reuse);b=next(x for x in newsum if x['method']==method and x['reuse']==reuse)
  rows.append({'method':method,'reuse':reuse,'previous_best_epoch':1 if method=='PA' else 13,'last_epoch':40,'best_rmse':float(a['rmse']),'last_rmse':float(b['rmse']),'rmse_change_percent':100*(float(b['rmse'])/float(a['rmse'])-1),'best_psnr':float(a['psnr']),'last_psnr':float(b['psnr']),'psnr_delta_db':float(b['psnr'])-float(a['psnr']),'best_ssim':float(a['pu_ms_ssim']),'last_ssim':float(b['pu_ms_ssim']),'ssim_delta':float(b['pu_ms_ssim'])-float(a['pu_ms_ssim'])})
with (ROOT/'last-vs-best.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['# 第 40 轮 last 对比此前 best','','相同 192 组测试样本、输入、reference、指标与代码；两个官方基线本次也重新推理。没有改变验证划分，也没有按测试集选择 checkpoint。','', '| 模型 | reuse | best轮次 | best RMSE | last RMSE | RMSE变化 | best PSNR | last PSNR | PSNR变化 | best SSIM | last SSIM |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in rows:text.append(f"| {x['method']} | {x['reuse']} | {x['previous_best_epoch']} | {x['best_rmse']:.6f} | {x['last_rmse']:.6f} | {x['rmse_change_percent']:+.2f}% | {x['best_psnr']:.3f} | {x['last_psnr']:.3f} | {x['psnr_delta_db']:+.3f} | {x['best_ssim']:.6f} | {x['last_ssim']:.6f} |")
text+=['','完整官方对比、分场景质量及性能见 REPORT.md。','基线逐样本复现最大绝对差见 audit.json。','本次结果只是指定 checkpoint 的测试成绩，不是重新选出的验证 best。']
(ROOT/'LAST_VS_BEST.md').write_text('\n'.join(text)+'\n')
audit={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'quality_records':len(new),'unique_method_samples':len(newmap),'baseline_max_abs_difference':baseline_diff,'checkpoint_hashes':plan['checkpoints'],'files':{p.name:sha(p) for p in ROOT.iterdir() if p.suffix in ['.py','.sh','.csv']},'best_source':str(OLD),'last_epochs':{k:backends[k]['epoch_zero_based']+1 for k in ['PA','C']}}
(ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('\n'.join(text))
print('AUDIT PASS',json.dumps(baseline_diff))
