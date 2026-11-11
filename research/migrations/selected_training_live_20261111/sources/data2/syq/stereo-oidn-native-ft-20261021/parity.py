"""Backend parity at unchanged weights/exposure; not a latency benchmark."""
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(90,repeat=True)
from native_ft_common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prior_quality_metrics',PRIOR/'quality.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
@torch.inference_mode()
def main():
    setup();print('native init',flush=True);native=NativeFT(1760,1680)
    print('torch init',flush=True);pt=old.Denoiser('mono-ft',1760,1680)
    print('embedded high init',flush=True)
    embedded=old.Native('rt-high',1760,1680)
    print('custom high init',flush=True);large=NativeFT(1760,1680,ROOT/'weights/rt_hdr_calb_cnrm_large.tza',quality='rt-high')
    rows=[]
    samples=read(c.cohort('kitchen')[0])['samples'][:2]
    for s in samples:
        print('sample',s['id'],flush=True)
        with np.load(s['sample_archive']['path']) as z:a={k:torch.from_numpy(z[k].copy()).cuda().float() for k in ('color','albedo','normal')}
        with np.load(s['static_archive']['path']) as z:t=torch.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
        prepared=pt.prepare(a);p=pt.finish(pt.forward(prepared),prepared)
        native.prepare(a);n=native.forward().clone()
        assert torch.isfinite(p).all() and torch.isfinite(n).all()
        mp=ev.metrics(p,t);mn=ev.metrics(n,t)
        diff=(p-n).abs()
        # Native and Torch FP16 convolution orders need not be bit-identical.
        # Record HDR differences and constrain perceptual quality deltas.
        delta={k:max(abs(x[k]-y[k]) for x,y in zip(mp,mn)) for k in ('hdr_rmse','psnr','ssim')}
        assert delta['psnr']<.15 and delta['ssim']<.001,delta
        # Verify extracted High archive equals built-in High under identical fixed exposure.
        large.prepare(a);embedded.prepare(a)
        for f in embedded.filters:
            large.lib.oidnSetFilterFloat(f,b'inputScale',float(large.exposure));embedded.lib.oidnCommitFilter(f)
        x=embedded.forward().clone();y=large.forward().clone()
        highdiff=float((x-y).abs().max());assert highdiff<1e-5,highdiff
        rows.append(dict(sample=s['id'],pt=mp,native=mn,metric_max_abs_delta=delta,
            hdr_output_abs_max=float(diff.max()),hdr_output_rmse=float(diff.double().square().mean().sqrt()),
            shared_exposure=float(native.exposure),high_extracted_vs_embedded_abs_max=highdiff))
    write(ROOT/'parity.json',dict(complete=True,latency_not_measured=True,rows=rows,native=native.metadata,high=large.metadata))
    for n in (native,embedded,large):n.close()
    print(read(ROOT/'parity.json'))
if __name__=='__main__':main()
