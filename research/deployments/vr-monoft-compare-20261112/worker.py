import os,sys,time,socket,array,json,importlib.util
from pathlib import Path
import torch as t
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];ROOT=REPO.parent
model=sys.argv[1];out=Path(sys.argv[2]);sock=sys.argv[3]
os.environ['SCF_BENCH_MODEL']='scf-'+model.lower()+'-on' if model!='RT Balanced' else 'scf-h16-on'
os.environ['SCF_H16_OPT']='1';os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
sys.path.insert(0,str(REPO/'tools'))
assert model=='RT Balanced'
INTEGRATION=Path('/ssd7/syq/scf-linux-integration-20261112')
os.environ['SCF_LOCAL_OUTPUT']=str(out)
sys.path.insert(0,str(INTEGRATION/'repo/tools'))
sys.path.insert(0,str(INTEGRATION/'port'))
spec=importlib.util.spec_from_file_location('motion_experiment',INTEGRATION/'repo/research/deployments/linux-return-20261112/experiment.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
rt=e.base.rt if model=='H1' else e.rt;bridge=rt.bridge
@t.inference_mode()
def main():
 rt.setup();server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(sock);server.listen(1)
 conn,_=server.accept();conn.settimeout(600);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
 fds=array.array('i')
 for lev,kind,v in anc:
  if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
 file=conn.makefile('rb');meta=bridge.receive(file);assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
 external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');inputs=bridge.unpack(buffer,1760,1680)
 sys.path.insert(0,str(REPO/'research/deployments/rtx4090/data2/syq/stereo-oidn-native-ft-20261021'))
 from native_ft_common import NativeFT
 weights=HERE/'mono-ft-on-epoch2000.tza'
 audit=json.loads((HERE/'weights-audit.json').read_text())
 import hashlib
 assert hashlib.sha256(weights.read_bytes()).hexdigest()==audit['export_sha256']
 pipe=NativeFT(1760,1680,weights,quality='rt-balanced')
 pipe.metadata.update(label='RT Balanced (Mono-FT)',source_checkpoint=audit['source_checkpoint'],source_checkpoint_sha256=audit['checkpoint_sha256'])
 (out/'model.json').write_text(json.dumps(pipe.metadata,indent=2))
 exposure=json.loads((ROOT/'outputs/vr-motion-preview-20261112'/out.parent.name/'display.json').read_text())['exposure']
 frames=[];rows=[];frame=0;bridge.send(conn,{'ok':True})
 while (request:=bridge.receive(file)) is not None:
  if model=='RT Balanced':pipe.prepare(inputs);result=pipe.forward()
  else:
   prepared=pipe.prepare(inputs,request['cameras'],e.Meter());y=pipe.run(prepared,e.Meter());native=pipe.native if model=='H1' else pipe.ad.native;result=native.inverse(y[0],prepared[1])
  inputs['color'].copy_(result);t.cuda.synchronize()
  if frame==29:
   assert bool(t.isfinite(result).all()),'Nonfinite warmup output'
   from linux_common import evidence
   evidence(pipe)
  if frame>=29:
   start=time.monotonic()
   # Only preview readback during recording; encoding happens after renderer exits.
   rgb=t.nn.functional.interpolate(result.float(),size=(880,840),mode='area').clamp_min(0)*exposure
   rgb=rgb/(1+rgb);rgb=t.where(rgb<=.0031308,rgb*12.92,1.055*rgb.pow(1/2.4)-.055)
   pixels=(rgb.clamp(0,1)*255+.5).to(t.uint8).permute(0,2,3,1).contiguous().cpu().numpy()
   frames.append((frame,pixels));rows.append(dict(frame=frame,preview_readback_ms=(time.monotonic()-start)*1000))
  bridge.send(conn,{'ok':True,'frame':request['frame']});frame+=1
 if model=='RT Balanced':pipe.close()
 conn.close();server.close()
 from linux_common import runtime_receipt
 runtime_receipt()
 (out/'recording.json').write_text(json.dumps(dict(frames=rows,preview_per_eye=[840,880],render_per_eye=[1680,1760],encoding_after_recording=True),indent=2))
 for frame,pixels in frames:
  Image.fromarray(np.concatenate(list(pixels),axis=1)).save(out/f'{frame:04d}.png',compress_level=1)
if __name__=='__main__':main()
