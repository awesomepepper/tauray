from experiment import *
@t.inference_mode()
def main():
 base.setup();h,w=64,80;out=[]
 projection=np.array([[1.2,0,.02,0],[0,1.3,-.01,0],[0,0,-1.01,-.1],[0,0,-1,0]],dtype=np.float64)
 yy,xx=t.meshgrid(t.arange(h//8,device='cuda'),t.arange(w//8,device='cuda'),indexing='ij');xx=xx*8+4;yy=yy*8+4
 vis=base.geo.Visibility(P/'build/libvisibility_h8.so',scale=8)
 for unusual in (False,True):
  ip=np.stack([np.linalg.inv(projection)]*2);iv=np.stack([np.eye(4)]*2)
  if unusual:ip[:,2,0]=.02;ip[:,2,1]=-.01
  iv[0,0,3]=-.005;iv[1,0,3]=.005;pv=np.linalg.inv(ip)@np.linalg.inv(iv)
  ip,iv,pv=[t.as_tensor(x,device='cuda') for x in (ip,iv,pv)]
  # Guard values after the matrices catch incorrect logical row indexing.
  owner=t.full((3,4,4),float('nan'),device='cuda',dtype=t.float64);owner[:2].copy_(iv);iv=owner[:2]
  d=t.full((2,1,h,w),.7,device='cuda');n=t.zeros((2,3,h,w),device='cuda');n[:,2]=1
  mat=t.zeros((2,4,h,w),device='cuda');key=t.ones((2,2,h,w),device='cuda',dtype=t.int32)
  for invalid in (False,True):
   if invalid:d[:,:,20:24,20:24]=float('nan');n[:,:,30:35,30:35]=0;key[0,:,40:45,40:45]=2
   a=base.prep.sparse_confidence(d,n,mat,key,ip,iv,pv,xx,yy);b=vis(d,n,mat,key,ip,iv,pv)
   error=float((a-b).abs().max());support=int(((a>0)!=(b>0)).sum())
   assert error<2e-5 and support==0,(unusual,invalid,error,support)
   out.append(dict(unusual_inverse=unusual,invalid_inputs=invalid,max_difference=error,support_mismatch=support))
 write(P/'visibility-regression.json',dict(passed=True,cases=out));print(out)
if __name__=='__main__':main()
