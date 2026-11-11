"""Lossless FP16 runtime export; recover High weights from the tested official binary."""
import ctypes, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
UP=Path('/data3/syq/mono-oidn-official-20260918/upstream')
sys.path.insert(0,str(UP/'training'))
import tza
from model import UNet,UNetLarge
LIB=Path('/data2/syq/residual-experts-oidn-test-20260915-jh0kuvyb/deps/oidn-2.5.1.x86_64.linux/lib/libOpenImageDenoise_core.so.2.5.1')
CP=Path('/data2/syq/stereo-oidn-official-six-20260919/results/mono-ft-on/checkpoints/epoch-2000.pth')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    torch.set_num_threads(4)
    out=ROOT/'weights';out.mkdir(parents=True,exist_ok=True)
    assert sha(CP)=='7e8cd58b177fbcf1b4385d41edc6e5f244287bd71fff5a7b4d367c5e332aba4b'
    saved=torch.load(CP,map_location='cpu',weights_only=True)
    state={k.removeprefix('network.'):v.half().cpu() for k,v in saved['model_state'].items()}
    UNet(9,3).load_state_dict(state,strict=True)
    ft=out/'mono-ft-on-epoch2000.tza';assert not ft.exists()
    with tza.Writer(str(ft)) as writer:
        for k,v in state.items():writer.write(k,v.numpy(),'oihw' if v.ndim==4 else 'x')
    reader=tza.Reader(str(ft));assert set(reader._table)==set(state)
    assert all(np.array_equal(reader[k][0],v.numpy()) for k,v in state.items())
    # The shipped binary exposes the actual embedded tensor archives as ELF symbols.
    # Extract both and verify Balanced against the independently available official TZA.
    lib=ctypes.CDLL(str(LIB));symbols=subprocess.check_output(['nm','-D','-S',str(LIB)],text=True).splitlines()
    extracted={}
    for name,net in [('rt_hdr_calb_cnrm',UNet(9,3)),('rt_hdr_calb_cnrm_large',UNetLarge(9,3))]:
        hits=[s.split() for s in symbols if name in s and s.split()[-1].endswith(name+'E')]
        assert len(hits)==1,hits
        _,size,_,symbol=hits[0];blob=(ctypes.c_ubyte*int(size,16)).in_dll(lib,symbol)
        path=out/(name+'.tza');assert not path.exists();path.write_bytes(bytes(blob))
        archive=tza.Reader(str(path));assert set(archive._table)==set(net.state_dict())
        values={k:torch.from_numpy(archive[k][0].copy()).float() for k in archive._table}
        net.load_state_dict(values,strict=True)
        assert all(torch.isfinite(v).all() for v in values.values())
        assert all(torch.equal(v,values[k]) for k,v in net.state_dict().items())
        extracted[name]=dict(path=str(path),sha256=sha(path),symbol=symbol,bytes=int(size,16),tensors=len(values),parameters=sum(p.numel() for p in net.parameters()))
    assert extracted['rt_hdr_calb_cnrm']['sha256']=='d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e'
    report=dict(complete=True,source_checkpoint=str(CP),checkpoint_sha256=sha(CP),export=str(ft),export_sha256=sha(ft),export_tensors=len(state),exact_fp16_roundtrip=True,
                official_library=str(LIB),official_library_sha256=sha(LIB),oidn_version='2.5.1',upstream_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),embedded_weights=extracted)
    (ROOT/'export-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
