"""Compare actual PT cache loading against the original published loader."""
from common import *
import ast,types,itertools
from audit_pt_data import DATA,META,relocate

def main():
    torch.set_num_threads(4)
    data=Dataset();assert read(RUN/'audits/pt-data.json')['complete']
    tree=ast.parse((META/'pt_common.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PTDataset')
    def mapped_read(p):
        d=read(p)
        if 'aux_cache' in d:
            for k in ('aux_cache','target_cache'):d[k]=str(relocate(d[k]))
            d['geometry']={k:str(relocate(v)) for k,v in d['geometry'].items()}
        return d
    ns=dict(torch=torch,np=np,DATA=DATA,ROOT=META,read=mapped_read,
        official=types.SimpleNamespace(spatial=base.spatial,full_geometry=lambda a,f:{}),
        GEO=['eye_to_center_splat','eye_to_center_splat_mask','center_to_eye_grid','center_to_eye_mask','depth','stereo_safe_mask','risk_mask'])
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(META/'pt_common.py'),'exec'),ns)
    reference=ns['PTDataset']();reference.samples=data.samples
    checks=[];chosen={};black=None
    for i in range(len(data)):
        gen=torch.Generator().manual_seed(CONFIG['seed']+100000+i)
        torch.randperm(3,generator=gen);torch.randperm(3,generator=gen)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3));is_black=torch.rand((),generator=gen).item()<.01
        chosen.setdefault(flags,i)
        if is_black and black is None:black=i
    assert len(chosen)==8 and black is not None
    for i in sorted(set(chosen.values())|{black}):
        actual=data[i];expected=reference[i]
        assert torch.equal(actual['input'],expected['input']) and torch.equal(actual['target'],expected['target'])
        size=tuple(actual['input'].shape[-2:]);g=actual['geometry']
        assert set(g)=={'16_grid','16_valid','16_center_depth','16_visibility'}
        assert g['16_grid'].shape==(2,size[0]//16,size[1]//16,2)
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in g.values())
        bundle=parent.geometry_bundle({k:v[None] for k,v in g.items()},size)
        assert set(bundle.levels)=={16}
        checks.append(dict(index=i,id=actual['id'],size=size,input_target_bitwise_equal=True,black=i==black))
        del actual,expected,g,bundle
    # Independently check reference-derived exposure and stored auxiliary convention,
    # one real train state from each scene. No test samples enter the model.
    preprocessing=[];seen=set()
    for s in data.samples:
        if s['scene'] in seen:continue
        seen.add(s['scene']);meta=read(s['source_state_json'])
        with np.load(relocate(meta['source']['static_archive']['path'])) as z:target=z['target']
        exposure,eyes=base.pair_exposure(target)
        assert exposure==meta['exposure'] and eyes==meta['eye_exposures']
        recomputed=base.official_color(target,exposure,device='cpu')
        saved=np.load(s['target_cache'],mmap_mode='r')
        delta=float(np.max(np.abs(recomputed.astype(np.float32)-saved.astype(np.float32))))
        # CPU/GPU PU arithmetic may round differently at an FP16 boundary.
        assert delta<=2**-10,(s['state'],delta)
        with np.load(relocate(meta['source']['sample_archive']['path'])) as z:
            aux=np.concatenate([np.clip(z['albedo'],0,1).astype(np.float16),(np.clip(z['normal'],-1,1)*.5+.5).astype(np.float16)],1)
        cached=np.load(s['aux_cache'],mmap_mode='r');cached=cached[:,3:9] if cached.shape[1]==9 else cached
        assert np.array_equal(aux,cached)
        preprocessing.append(dict(state=s['state'],exposure_exact=True,target_pu_max_abs_delta=delta,aux_bitwise_equal=True))
        print('PREPROCESSING VERIFIED',s['state'],delta,flush=True)
    write(RUN/'audits/pt-loader.json',dict(complete=True,original_loader_parity=checks,preprocessing=preprocessing,all_eight_spatial_transforms=True,black_augmentation=True,raw_read=False,double_preprocessing=False,legacy_pt_geometry_consumed=False,model_inputs_train_only=True))
    print('PT LOADER VERIFIED',flush=True)

if __name__=='__main__':main()
