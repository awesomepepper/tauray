from common import *
import csv

def main():
    combined={};csvrows=[];lines=['DC6-OIDN final epoch 2000: reuse-on / reuse-off','',
        'DC6 measured in this run. Baselines reuse identical samples and protocol; Official-Weights is PyTorch, not native RT.',
        'SCF/off remains paused and is not represented by incomplete weights.','']
    for layer,title in [('kitchen','未见场景 kitchen'),('oldnoise','旧姿态＋旧噪声'),('newnoise','旧姿态＋新噪声'),('newpose','新姿态＋新噪声')]:
        combined[layer]={};lines.extend([title,'','| Reuse | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---|---:|---:|---:|'])
        for mode in ('on','off'):
            mf,prior=cohort(layer,mode);fresh=read(OUT/'evaluation'/layer/mode/'summary.json');assert fresh['complete']
            ids={s['id'] for s in read(mf)['samples']};assert set(fresh['samples'])==ids
            status=read(OUT/'results'/('dc6-'+mode)/'status.json');assert status['epoch']==2000 and fresh['checkpoint']['sha256']==status['checkpoint_sha256']
            old=read(prior/'summary.json');wc=read(Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/mode/'summary.json')
            assert wc['complete'] and set(wc['samples'])==ids
            values={**old['results'],**wc['results'],**fresh['results']}
            keys=[('noisy','Noisy'),('official-weight','Official-Weights'),('mono-ft-'+mode,'Mono-FT'),('pa-'+mode,'PA'),('c-'+mode,'C'),('wc-'+mode,'WC-OIDN')]
            if mode=='on':
                scf=read(Path('/data2/syq/stereo-oidn-scf-20261008/evaluation/epoch-2000')/layer/'summary.json')
                assert scf['complete'] and set(scf['samples'])==ids;values.update(scf['results']);keys.append(('scf-on','SCF-OIDN'))
            keys.append(('dc6-'+mode,'DC6-OIDN'));combined[layer][mode]=values
            for key,label in keys:
                v=values[key];assert all(math.isfinite(v[k]) for k in ('hdr_rmse','psnr','ssim'))
                lines.append(f"| {mode} | {label} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
                csvrows.append([layer,mode,label,v['hdr_rmse'],v['psnr'],v['ssim']])
        lines.append('')
    (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    with (OUT/'results-summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cohort','reuse','model','hdr_rmse','srgb_psnr','srgb_ssim']);w.writerows(csvrows)
    write(OUT/'results-summary.json',dict(complete=True,results=combined,unix=time.time()))
if __name__=='__main__':main()
