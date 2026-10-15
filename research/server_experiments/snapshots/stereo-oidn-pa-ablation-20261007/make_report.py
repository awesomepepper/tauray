"""Generate the requested four tables only from completed, finite evaluations."""
from pathlib import Path
import json,csv,hashlib
P=Path(__file__).resolve().parent;BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
def read(p):return json.loads(p.read_text())
def main():
    plan=read(P/'plan.json')
    for name in plan['jobs']:
        s=read(P/'results'/name/'status.json');assert s['stage']=='complete' and s['epoch']==2000
    labels={'kitchen':'未见场景 kitchen','oldnoise':'旧姿态＋旧噪声','newnoise':'旧姿态＋新噪声','newpose':'新姿态＋新噪声'}
    results={};csv_rows=[];lines=['PA-V / PA-W / PA-VW：正式最终结果','',
        '六个新模型均从官方权重独立初始化，训练2000轮；无验证选模。reuse off/on分开训练。',
        'PA-V采用本眼完整深层旁路，参数共享但计算增加；不是放开无效中央坐标。',
        'HDR RMSE↓，sRGB PSNR↑，sRGB SSIM↑；与上一轮相同曝光、官方指标及样本。',
        'Noisy/Official/Mono-FT/原PA/C复用同一批数据旧评测；三个新模型为本轮最终权重实测。','']
    for layer,title in labels.items():
        lines.extend([title,'','| Reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---|---:|---:|---:|'])
        for mode in ('off','on'):
            new=read(P/'evaluation'/layer/mode/'summary.json');assert new['complete']
            if layer=='kitchen':old_path=BASE/'evaluation-hdr-20260923'/mode/'summary.json'
            elif layer=='oldnoise':old_path=BASE/'evaluation-train-spot-20260923'/mode/'summary.json'
            else:old_path=BASE/'three-layer-spot-20260923/evaluation'/layer/mode/'summary.json'
            old=read(old_path);merged={**old['results'],**new['results']};results[layer+'-'+mode]=merged
            for key,label in [('noisy','Noisy'),('official-weight','Official-Weights'),('mono-ft-'+mode,'Mono-FT'),('pa-'+mode,'PA'),('c-'+mode,'C'),('pa-v-'+mode,'PA-V'),('pa-w-'+mode,'PA-W'),('pa-vw-'+mode,'PA-VW')]:
                v=merged[key];lines.append(f"| {mode} | {label} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
                csv_rows.append([layer,mode,label,v['hdr_rmse'],v['psnr'],v['ssim'],v['pairs']])
        lines.append('')
    text='\n'.join(lines)+'\n';(P/'RESULTS.txt').write_text(text)
    (P/'results-summary.json').write_text(json.dumps(dict(complete=True,results=results),indent=2)+'\n')
    with (P/'results-summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cohort','reuse','model','hdr_rmse','srgb_psnr','srgb_ssim','pairs']);w.writerows(csv_rows)
    print(text)
if __name__=='__main__':main()
