from common import *
def main():
    combined={};lines=['WC-OIDN final epoch 2000: quality evaluation','',
        'WC measured in this run; prior baselines reused only for identical samples/protocol. Official-Weights is not native RT.','']
    for mode in ('on','off'):
        combined[mode]={}
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            mf,prior=cohort(layer,mode);fresh=read(OUT/'evaluation'/layer/mode/'summary.json');assert fresh['complete']
            assert set(fresh['samples'])=={s['id'] for s in read(mf)['samples']}
            values={**read(prior/'summary.json')['results'],**fresh['results']}
            if mode=='on':
                scf=read(Path('/data2/syq/stereo-oidn-scf-20261008/evaluation/epoch-2000')/layer/'summary.json')
                assert set(scf['samples'])==set(fresh['samples']);values.update(scf['results'])
            combined[mode][layer]=values
            lines.extend([f'{layer} / reuse-{mode}','','| Method | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |','|---|---:|---:|---:|'])
            keys=['noisy','official-weight','mono-ft-'+mode,'pa-'+mode,'c-'+mode]+(['scf-on'] if mode=='on' else [])+['wc-'+mode]
            for k in keys:
                v=values[k];lines.append(f"| {k} | {v['hdr_rmse']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} |")
            lines.append('')
    (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    write(OUT/'results-summary.json',dict(complete=True,results=combined,unix=time.time()))
if __name__=='__main__':main()
