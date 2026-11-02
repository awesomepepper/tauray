from experiment import *
@t.inference_mode()
def main():
 base.setup();d=OLD/'live/staircase-p00-scf-h8-wide'
 with np.load(d/'quality-raw-aovs.npz') as z:a={k:t.from_numpy(z[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in z}
 cams=read(d/'quality-cameras.json');pipe=Pipeline(*a['color'].shape[-2:],'all')
 def eager():
  p=pipe.prepare(a,cams,Meter());y=pipe.run(p,Meter());return pipe.ad.native.inverse(y[0],p[1])
 for _ in range(4):ref=eager()
 t.cuda.synchronize();camera=pipe.camera
 g=t.cuda.CUDAGraph();pipe.camera=lambda p,c:None
 try:
  with t.cuda.graph(g):
   prepared=pipe.prepare(a,cams,Meter());y=pipe.run(prepared,Meter());hdr=pipe.ad.native.inverse(y[0],prepared[1])
 finally:pipe.camera=camera
 result=dict(capture=True,cases=[])
 # Fresh pixels and changed camera on every case, not frozen frame playback.
 for i in range(4):
  a['color'].mul_(.99)
  for e in cams:
   iv=np.asarray(cams[e]['inverse_view']).reshape(4,4).T.copy();iv[1,3]+=.0001
   cams[e]['inverse_view']=iv.T.reshape(-1).tolist();cams[e]['view']=np.linalg.inv(iv).T.reshape(-1).tolist()
  ref=eager();ref2=eager();pipe.camera(pipe.p,cams);g.replay();t.cuda.synchronize()
  normal=pipe.prepare(a,cams,Meter())
  equal={k:t.equal(getattr(prepared[2].levels[8],k),getattr(normal[2].levels[8],k)) for k in ('grid','valid','center_depth','visibility')}
  equal['input']=t.equal(prepared[0],normal[0]);equal['exposure']=t.equal(prepared[1],normal[1])
  delta=float((hdr-ref).abs().max());self_delta=float((ref2-ref).abs().max())
  case=dict(exact_geometry=equal,max_hdr_difference=delta,eager_repeat_difference=self_delta,finite=bool(t.isfinite(hdr).all()))
  result['cases'].append(case);print(case,flush=True)
  assert all(equal.values()) and case['finite'] and delta<=max(1e-4,self_delta*4),case
 for name,fn in [('eager',eager),('graph',lambda:(pipe.camera(pipe.p,cams),g.replay()))]:
  t.cuda.synchronize();start=time.perf_counter()
  for _ in range(100):fn()
  t.cuda.synchronize();result[name+'_wall_ms']=(time.perf_counter()-start)*10
 result['passed']=True;write(P/'graph-trial.json',result);print(result,flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  write(P/'graph-trial-failed.json',dict(passed=False,error=traceback.format_exc()));raise
