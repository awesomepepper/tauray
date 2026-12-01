import os,sys,importlib.util,time
# Avoid collision with the frozen model's module named common.
from common import *
sys.modules.pop('common',None)
import torch

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def export_off(e):
    row=e.MODEL_ROWS['mono-ft-off'];cp=e.DEPLOY/row['checkpoint'].lstrip('/')
    expected=next(r['sha256'] for r in e.INVENTORY['files'] if r['original']==row['checkpoint'])
    assert sha(cp)==expected
    sys.path.insert(0,str(e.DEPLOY/'data3/syq/mono-oidn-official-20260918/upstream/training'))
    import tza
    state={k.removeprefix('network.'):v.half().cpu() for k,v in torch.load(cp,map_location='cpu',weights_only=True)['model_state'].items()}
    path=OUT/'weights/mono-ft-off-epoch2000.tza';path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with tza.Writer(str(path)) as w:
            for k,v in state.items():w.write(k,v.numpy(),'oihw' if v.ndim==4 else 'x')
    r=tza.Reader(str(path));assert set(r._table)==set(state)
    assert all(np.array_equal(r[k][0],v.numpy()) for k,v in state.items())
    write(OUT/'weights/export-audit.json',dict(checkpoint=str(cp),checkpoint_sha256=expected,export=str(path),export_sha256=sha(path),exact_fp16_roundtrip=True))
    return path

def main():
    name,trajectory=sys.argv[1:3];selection=sys.argv[3] if len(sys.argv)>3 else None;limit=int(selection) if selection and not selection.startswith('--frames=') else None
    os.environ['SCF_BENCH_MODEL']='scf-h16-local-direct-on' if name=='h16-lsd-on' else 'mono-ft-off'
    e=module('quality_experiment',REPO/'research/deployments/scf-common-opt-20261111/experiment.py');e.setup()
    folder=OUT/'capture'/trajectory/name
    frames=read(folder/'capture/manifest.json')['frames'];frames=frames[:limit] if limit else frames
    if selection and selection.startswith('--frames='):
        wanted=set(map(int,selection.split('=',1)[1].split(',')));frames=[f for f in frames if f['frame'] in wanted]
    if name=='h16-lsd-on':net=e.Pipeline(H,W,'optimized')
    else:
        n=module('quality_native_ft',e.DEPLOY/'data2/syq/stereo-oidn-native-ft-20261021/native_ft_common.py')
        net=n.NativeFT(H,W,weights=export_off(e))
    write(OUT/'predictions'/trajectory/name/'model.json',net.metadata)
    with torch.inference_mode():
        for frame in frames:
            i=frame['frame'];dest=OUT/'predictions'/trajectory/name/f'{i:06d}.npy'
            if dest.exists():continue
            a={k:torch.from_numpy(v).cuda() for k,v in inputs(folder/'capture',frame,name=='h16-lsd-on').items()}
            if name=='h16-lsd-on':
                p=net.prepare(a,frame['cameras'],e.Meter());y=net.run(p,e.Meter());hdr=net.ad.native.inverse(y[0],p[1])
                if i==frames[0]['frame']:
                    # Compare optimized inference against the original network on identical prepared inputs.
                    q=net.prepare(a,frame['cameras'],e.Meter(),True)
                    ref=net.pu.inverse(net.run(q,e.Meter(),True)[0].float().clamp_min(0))/q[1]
                    relative=float((hdr-ref).square().mean().sqrt()/ref.square().mean().sqrt())
                    assert relative<.005,relative
                    write(dest.parent/'parity.json',dict(relative_hdr_rmse=relative,threshold=.005))
            else:net.prepare(a);hdr=net.forward()
            assert hdr.shape==(2,3,H,W) and torch.isfinite(hdr).all()
            save_array(dest,hdr.cpu().numpy())
            print('inferred',name,trajectory,i,flush=True)
    write(OUT/'predictions'/trajectory/name/('pilot-complete.json' if selection else 'complete.json'),dict(frames=len(frames),complete=True))

if __name__=='__main__':main()
