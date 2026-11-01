from bench_common import *
@t.inference_mode()
def main():
 setup();d=P/'failed/staircase-p00-scf-h8-wide-repeat'
 with np.load(d/'quality-raw-aovs.npz') as z:a={k:t.from_numpy(z[k].copy()).cuda().permute(0,2,3,1).contiguous().permute(0,3,1,2) for k in z}
 pipe=Pipeline(*a['color'].shape[-2:]);b=pipe.prepare(a,read(d/'quality-cameras.json'),Meter(),True);o=pipe.prepare(a,read(d/'quality-cameras.json'),Meter())
 mf,_=c.cohort('oldnoise');s=next(s for s in read(mf)['samples'] if s['scene']=='staircase' and s['pose_id']=='p00')
 with np.load(s['static_archive']['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
 padded=t.nn.functional.pad(b[0],(0,0,0,0,0,7)).flatten(0,1).contiguous(memory_format=t.channels_last).unsqueeze(0)
 variants={
 'original':(b[0],b[1],b[2],False,False),
 'geometry_only':(b[0],b[1],o[2],False,False),
 'pack_only':(o[0][:,:,:9],o[1],b[2],False,False),
 'network_only':(padded,b[1],b[2],True,False),
 'inverse_only':(b[0],b[1],b[2],False,True),
 'optimized':(*o,True,True)}
 result={}
 for name,(x,exp,g,opt,inv) in variants.items():
  vals=[]
  for i in range(14):
   with t.autocast('cuda',dtype=t.float16):y=pipe.run((x,exp,g),Meter()) if opt else pipe.net(x,g)
   h=pipe.ad.native.inverse(y[0],exp) if inv else c.base.PUTransferFunction().inverse(y[0].float().clamp_min(0))/exp
   if i>=2:vals.append([float((h[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
  result[name]=dict(hdr_mean=np.mean(vals,axis=0).tolist(),repeats=vals,metrics=metrics(h,target));print(name,result[name]['hdr_mean'],flush=True)
 write(P/'staircase-live-diagnosis.json',result)
if __name__=='__main__':main()
