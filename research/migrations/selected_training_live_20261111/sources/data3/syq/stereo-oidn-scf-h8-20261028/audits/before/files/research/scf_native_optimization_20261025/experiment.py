import os,sys,json,time,hashlib,statistics,argparse,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-scf-h4-forward-opt-20261025')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
sys.path.insert(0,str(OLD))
import staged as old
# Keep all newly generated compiler artifacts separate from previous results.
for k,sub in (('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')):
    (P/sub).mkdir(exist_ok=True);os.environ[k]=str(P/sub)
import torch,numpy as np,importlib.util
spec=importlib.util.spec_from_file_location('inference_tail',REPO/'research/stereo_oidn/stereo_oidn/inference_tail.py')
tails=importlib.util.module_from_spec(spec);spec.loader.exec_module(tails)
spec=importlib.util.spec_from_file_location('inference_blocks',REPO/'research/stereo_oidn/stereo_oidn/inference_blocks.py')
blocks=importlib.util.module_from_spec(spec);spec.loader.exec_module(blocks)
spec=importlib.util.spec_from_file_location('inference_aligned_tail',REPO/'research/stereo_oidn/stereo_oidn/inference_aligned_tail.py')
aligned=importlib.util.module_from_spec(spec);spec.loader.exec_module(aligned)
from validate_bench import metric,timed

def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(d,indent=2)+'\n')

def per_eye(y,target,exposure):
    spec=importlib.util.spec_from_file_location('native_opt_quality',Path('/data2/syq/stereo-oidn-rt-comparison-20261021/quality.py'))
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    hdr=old.c.base.PUTransferFunction().inverse(y[0].float().clamp_min(0))/exposure
    return [{k:v[k] for k in ('hdr_rmse','psnr','ssim')} for v in q.metrics(hdr,target)]

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',default='compiled',choices=['compiled','aligned','aligned+encode','aligned+h2','aligned+outer','fused','fused-pad','split','split-pad','split-pad+encode','split-pad+h2','split-pad+trunk','split-pad+outer','split-pad+all'])
    p.add_argument('--scene',default='kitchen');p.add_argument('--pose',default='p00');p.add_argument('--tag',default='screen');a=p.parse_args()
    old.setup()
    # Only run after an explicit checkpoint-boundary pause has completed.
    assert (P/'training-paused.json').exists(),'Training must be safely paused before timing'
    x,geo,exposure,target,sample=old.sample(a.scene,a.pose);net=old.model()
    base=old.Staged(net,packed_gather=True,batched_fusion=True,compile_parts=True)
    def baseline():
        with torch.autocast('cuda',dtype=torch.float16):return base(x,geo)
    for _ in range(8):reference=baseline()
    refmetric=metric(reference,target,exposure)
    reference_eyes=per_eye(reference,target,exposure)
    if a.variant=='compiled':adapter=base
    else:
        adapter=old.Staged(net,packed_gather=True,batched_fusion=True,compile_parts=True)
        tail=a.variant.split('+')[0]
        adapter.fn_h1=aligned.AlignedDecoderTail(net.mono) if tail=='aligned' else tails.FusedDecoderTail(net.mono,split=tail.startswith('split'),padded=tail.endswith('pad'))
        if '+' in a.variant:
            extra=blocks.FusedBlocks(net.mono);selection=a.variant.split('+')[1]
            if selection in ('encode','outer','all'):adapter.fn_encode=extra.encode
            if selection in ('trunk','all'):adapter.fn_trunk=extra.trunk
            if selection in ('h2','outer','all'):adapter.fn_h2=extra.decode_h2
    def fn(events=None):
        with torch.autocast('cuda',dtype=torch.float16):return adapter(x,geo,events)
    result=dict(variant=a.variant,scene=a.scene,pose=a.pose,sample=sample['id'],checkpoint=str(old.CHECKPOINT),checkpoint_sha256=old.CHECKSUM,
                python=sys.executable,torch=torch.__version__,gpu=str(torch.cuda.get_device_properties(0)),reference_metrics=refmetric,
                source={str(f):old.sha(f) for f in (Path(__file__),OLD/'staged.py',REPO/'research/stereo_oidn/stereo_oidn/inference_tail.py',REPO/'research/stereo_oidn/stereo_oidn/inference_blocks.py',REPO/'research/stereo_oidn/stereo_oidn/inference_aligned_tail.py')})
    try:
        for _ in range(8):y=fn()
        m=metric(y,target,exposure);result['metrics']=m
        result['metric_deltas']={k:m[k]-refmetric[k] for k in m}
        result['per_eye_metrics']=per_eye(y,target,exposure)
        result['per_eye_reference']=reference_eyes
        result['pu_rmse']=float((y.float()-reference.float()).square().mean().sqrt())
        result['pu_max_abs']=float((y.float()-reference.float()).abs().max())
        result['finite']=bool(torch.isfinite(y).all())
        result['quality_pass']=result['finite'] and abs(m['hdr_rmse']-refmetric['hdr_rmse'])<max(1e-5,refmetric['hdr_rmse']*.001) and abs(m['psnr']-refmetric['psnr'])<.01 and abs(m['ssim']-refmetric['ssim'])<.0001
        result['per_eye_quality_pass']=all(abs(n['hdr_rmse']-r['hdr_rmse'])<max(1e-5,r['hdr_rmse']*.001) and abs(n['psnr']-r['psnr'])<.01 and abs(n['ssim']-r['ssim'])<.0001 for n,r in zip(result['per_eye_metrics'],reference_eyes))
        result['quality_pass']=result['quality_pass'] and result['per_eye_quality_pass']
        # Record performance even if numerical tolerance fails; do not accept it.
        result['total']=timed(fn)
        ev=[torch.cuda.Event(enable_timing=True) for _ in range(len(old.NAMES)+1)]
        result['staged']=timed(lambda:fn(ev),stages=ev)
        result['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        result['complete']=True
    except Exception:result.update(complete=False,error=traceback.format_exc())
    write(P/'results'/f'{a.tag}-{a.scene}-{a.pose}-{a.variant}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('total','staged')},indent=2),flush=True)
    if result['complete']:print('TIMING',result['total']['median'],result['staged']['median'],flush=True)
    else:raise RuntimeError(result['error'])
if __name__=='__main__':main()
