from seven_common import *
import importlib.util
@torch.inference_mode()
def main():
    setup();assert_paused()
    # Diagnostic parity: eliminate nondeterministic cuDNN convolution choices.
    # Formal timing retains the established benchmark=True inference protocol.
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    raw=np.load('/data2/syq/stereo-oidn-prep-opt-20261021/full-raw.npz')
    a={k:torch.tensor(raw[k],device='cuda').permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in raw}
    cameras=read('/data2/syq/stereo-oidn-prep-opt-20261021/full-cameras.json');h,w=a['color'].shape[-2:]
    x,exp=old.prepare(a);vis=bridge.confidence(a,cameras);checks=read(ROOT/'preflight.json')['checks'] if (ROOT/'preflight.json').exists() else {}
    for method in METHODS:
        if method in checks and not method.startswith('scf-'):continue
        n=Denoiser(method,h,w);p=n.prepare(a,cameras);y=n.finish(n.forward(p),p)
        assert torch.isfinite(y).all();rec=dict(metadata=n.metadata,finite=True,cudnn_deterministic=True)
        if not n.native:
            assert torch.equal(x,p[0]) and torch.equal(exp,p[1]),method
            geo=bridge.geometry_from_ndc_capture(a['depth'][None],cameras,visibility=vis,canvas_padding=(0,n.padding)) if n.scf else None
            if geo:
                rec['geometry']={}
                for scale,g in p[2].levels.items():
                    rec['geometry'][scale]={}
                    for field in ('grid','valid','center_depth','visibility'):
                        if scale==2 and field=='visibility':continue
                        u,v=getattr(g,field),getattr(geo.levels[scale],field)
                        delta=float((u-v).abs().max());rec['geometry'][scale][field]=delta
                        assert torch.allclose(u,v,atol=2e-6,rtol=1e-5),(method,scale,field,delta)
            baseline=n.finish(n.forward((x,exp,geo)),(x,exp,geo))
            rec['output_max_abs']=float((y-baseline).abs().max())
            rec['output_rmse']=float((y-baseline).square().mean().sqrt())
            repeat=n.finish(n.forward((x,exp,geo)),(x,exp,geo))
            rec['repeat_rmse']=float((repeat-baseline).square().mean().sqrt())
            # Soft-splat atomic sums are nondeterministic even for identical inputs.
            # Compare against repeated baseline and bound actual quality-metric drift.
            specq=importlib.util.spec_from_file_location('preflight_quality',old.ROOT/'quality.py')
            qm=importlib.util.module_from_spec(specq);specq.loader.exec_module(qm)
            audit=read('/data2/syq/stereo-oidn-prep-opt-20261021/quality-regression.json')
            assert sha(audit['target']['path'])==audit['target']['sha256']
            with np.load(audit['target']['path']) as z:target=torch.from_numpy(z['target'].copy()).cuda().float()
            bm,om=qm.metrics(baseline,target),qm.metrics(y,target)
            rec['metric_deltas']={k:max(abs(bm[e][k]-om[e][k]) for e in (0,1)) for k in ('hdr_rmse','psnr','ssim')}
            rec['baseline_metrics']=bm;rec['optimized_metrics']=om;rec['repeat_metrics']=qm.metrics(repeat,target)
            write(ROOT/f'parity-detail-{method}.json',rec)
            assert rec['output_rmse']<max(1e-4,rec['repeat_rmse']*3),(method,rec)
            assert all(rec['metric_deltas'][k]<v for k,v in (('hdr_rmse',1e-5),('psnr',.001),('ssim',1e-5)))
            del repeat,target
            if method=='scf-original':
                path=Path('/data2/syq/stereo-oidn-scf-20261008/code/stereo_oidn/scf_model.py')
                spec=importlib.util.spec_from_file_location('stereo_oidn.original_comparison',path)
                mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
                legacy=mod.StereoCenterFusionOIDN().cuda().half().eval();legacy.load_state_dict(n.net.state_dict())
                legacy_geo=SCFGeometry(geo.levels,geo.image_size,schema='scf-physical-center-v1')
                with torch.autocast('cuda',dtype=torch.float16):z=legacy(x,legacy_geo)[0]
                z=n.finish(z,(x,exp,geo));rec['legacy_rmse']=float((z-baseline).square().mean().sqrt())
                assert rec['legacy_rmse']<max(1e-4,rec['repeat_rmse']*3)
                del legacy,z
            del baseline
        if n.native:n.native.close()
        checks[method]=rec;write(ROOT/'preflight.json',dict(complete=False,checks=checks))
        print('PASS',method,rec,flush=True);del n,p,y;torch.cuda.empty_cache()
    write(ROOT/'preflight.json',dict(complete=True,checks=checks,unix=time.time()))
if __name__=='__main__':main()
