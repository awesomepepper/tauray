from experiment import *
import subprocess,hashlib,statistics
@t.inference_mode()
def main():
 base.setup();src=base.R/'research/stereo_oidn/stereo_oidn/native_inference/visibility_h8.cu';libs={128:P/'build/libvisibility_h8.so'}
 for size in (64,256):
  dest=P/'build'/f'libvisibility_h8_b{size}.so';assert not dest.exists()
  cmd=['/usr/local/cuda-12.8/bin/nvcc','-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false',f'-DSCF_VIS_THREADS={size}','-gencode=arch=compute_86,code=sm_86',str(src),'-o',str(dest)]
  subprocess.run(cmd,check=True);libs[size]=dest
  write(dest.with_suffix('.so.json'),dict(command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
 old=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102/live/staircase-p00-scf-h8-wide')
 with np.load(old/'quality-raw-aovs.npz') as z:a={k:t.from_numpy(z[k].copy()).cuda() for k in z.files}
 cams=read(old/'quality-cameras.json');from types import SimpleNamespace
 h,w=a['depth'].shape[-2:];p=SimpleNamespace(h=h,w=w,padding=512,raw_xy=t.empty(0,device='cuda'),camera_updates=0)
 base.geo.update_camera(p,cams);ops={k:base.geo.Visibility(v,scale=8) for k,v in libs.items()}
 args=(a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64)
 expected=ops[128](*args);samples={k:[] for k in ops}
 for k,fn in ops.items():
  assert t.equal(expected,fn(*args))
  for _ in range(12):fn(*args)
 for trial in range(8):
  for k in ((128,64,256) if trial%2==0 else (256,64,128)):
   start=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True);start.record()
   for _ in range(50):ops[k](*args)
   end.record();end.synchronize();samples[k].append(start.elapsed_time(end)/50)
 result=dict(passed=True,scope='H8 sparse visibility, real staircase AOVs, identical outputs, alternating block sizes; isolated diagnostic not full frame',samples=samples,median_ms={k:statistics.median(v) for k,v in samples.items()})
 write(P/'visibility-tuning.json',result);print(result,flush=True)
if __name__=='__main__':main()
