"""Add linear-HDR RMSE, preserving the final kitchen evaluator and old reports."""
import sys,importlib.util,statistics,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
OUT=Path(__file__).resolve().parent

def main(mode):
    source=ROOT/'evaluation-20260923/evaluate.py'
    spec=importlib.util.spec_from_file_location('hdr_evaluator',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    old_metrics=module.metrics
    def metrics(output,target):
        rows=old_metrics(output,target)
        for eye,row in enumerate(rows):
            # Original linear radiance after inverse PU / noisy-only exposure.
            # No tonemap, normalization, clipping of highlights or validity mask.
            mse=float((output[eye].double()-target[eye].double()).square().mean())
            row.update(hdr_mse=mse,hdr_rmse=math.sqrt(mse))
            assert math.isfinite(mse)
        return rows
    module.metrics=metrics;module.OUT=OUT
    write(OUT/f'{mode}-launch.json',dict(script=record(__file__),base_evaluator=record(source),
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],python=sys.executable,
        hdr_metric='per-eye sqrt(mean over RGB and all pixels of squared original-linear-HDR error); mean over 64 eye images',
        global_hdr_rmse_also_saved=True,previous_report=str(ROOT/'evaluation-final-20260923'/mode/'summary.json')))
    module.main(mode)
    rows=[json.loads(line) for line in (OUT/mode/'samples.jsonl').read_text().splitlines()]
    summary=read(OUT/mode/'summary.json');previous=read(ROOT/'evaluation-final-20260923'/mode/'summary.json')
    assert summary['complete'] and not summary['missing']
    for name,result in summary['results'].items():
        vals=[v for row in rows if row['model']==name for v in row['metrics']]
        assert len(vals)==64
        result['hdr_rmse']=statistics.mean(v['hdr_rmse'] for v in vals)
        result['hdr_rmse_global']=math.sqrt(statistics.mean(v['hdr_mse'] for v in vals))
        result['prior_psnr_difference']=result['psnr']-previous['results'][name]['psnr']
        result['prior_ssim_difference']=result['ssim']-previous['results'][name]['ssim']
        assert abs(result['prior_psnr_difference'])<.001
        assert abs(result['prior_ssim_difference'])<.00001
    summary['hdr_metric']='Mean of per-eye linear-HDR RMSE, 64 eye images; original scene radiance units'
    summary['augmentation']='none; full frame 1680x1760'
    write(OUT/mode/'summary.json',summary)
    write(OUT/f'{mode}-complete.json',dict(complete=True,summary=record(OUT/mode/'summary.json')))
    print(json.dumps(summary['results'],indent=2),flush=True)

if __name__=='__main__':main(sys.argv[1])
