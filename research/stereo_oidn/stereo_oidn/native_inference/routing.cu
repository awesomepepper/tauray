// Independently implemented SCF-specific inference kernels. The single-pass
// atomic-scatter approach is informed by StereoFG softsplat; SCF's separate
// geometric support, masks, grid convention and normalization are preserved.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
struct Meta {int dst[4];float weight[4];float geom[4];};
__global__ void metadata(const half* f,const float* g,const float* m,const half* l,Meta* out,int n,int c,int h,int w,int oh,int ow){
 int p=blockIdx.x*blockDim.x+threadIdx.x,hw=h*w;if(p>=n*hw)return;
 int eye=p/hw,q=p%hw;float mask=m[p],score=__half2float(l[p]),gx=g[p*2],gy=g[p*2+1];
 bool active=mask>0.f&&isfinite(mask)&&isfinite(score)&&isfinite(gx)&&isfinite(gy);
 for(int k=0;k<c;++k)active=active&&isfinite(__half2float(f[(eye*c+k)*hw+q]));
 active=active&&fabsf(gx)<=2.f&&fabsf(gy)<=2.f;
 Meta a;
 if(!active){for(int j=0;j<4;++j){a.dst[j]=-1;a.weight[j]=0;a.geom[j]=0;}out[p]=a;return;}
 float x=((gx+1.f)*ow-1.f)*.5f,y=((gy+1.f)*oh-1.f)*.5f;
 int ix=(int)floorf(x),iy=(int)floorf(y);float fx=x-ix,fy=y-iy;
 float importance=expf(fminf(fmaxf(score,-12.f),12.f));mask=fminf(fmaxf(mask,0.f),1.f);
 for(int j=0;j<4;++j){int dx=j%2,dy=j/2,px=ix+dx,py=iy+dy;
   bool inside=px>=0&&px<ow&&py>=0&&py<oh;
   float bw=(dx?fx:1-fx)*(dy?fy:1-fy);
   a.dst[j]=inside?eye*oh*ow+py*ow+px:-1;
   a.geom[j]=inside?bw*mask:0.f;a.weight[j]=a.geom[j]*importance;
 }out[p]=a;
}
__global__ void scatter(const half* f,const Meta* meta,float* accum,int n,int c,int hw,int dhw){
 // Warp lanes span adjacent source pixels for coalesced NCHW input reads.
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*c*hw)return;
 int eye=i/(c*hw),ch=i/hw%c,p=i%hw;Meta a=meta[eye*hw+p];
 float v=__half2float(f[i]);
 for(int j=0;j<4;++j){int dst=a.dst[j];if(dst<0)continue;
   int e=dst/dhw,q=dst%dhw;
   atomicAdd(accum+(e*(c+2)+ch)*dhw+q,v*a.weight[j]);
   if(ch==0){atomicAdd(accum+(e*(c+2)+c)*dhw+q,a.weight[j]);atomicAdd(accum+(e*(c+2)+c+1)*dhw+q,a.geom[j]);}
 }
}
__global__ void normalize(const float* acc,half* out,half* cov,int n,int c,int hw){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*c*hw)return;
 int e=i/(c*hw),ch=i/hw%c,p=i%hw;float d=fmaxf(acc[(e*(c+2)+c)*hw+p],1e-12f);
 out[i]=__float2half_rn(acc[(e*(c+2)+ch)*hw+p]/d);
 if(ch==0)cov[e*hw+p]=__float2half_rn(fminf(fmaxf(acc[(e*(c+2)+c+1)*hw+p],0.f),1.f));
}
extern "C" int scf_splat(void* f,void* g,void* m,void* l,void* meta,void* acc,void* out,void* cov,int n,int c,int h,int w,int oh,int ow,void* stream){
 auto s=(cudaStream_t)stream;
 cudaError_t err=cudaMemsetAsync(acc,0,(size_t)n*(c+2)*oh*ow*sizeof(float),s);if(err)return err;
 metadata<<<(n*h*w+255)/256,256,0,s>>>((half*)f,(float*)g,(float*)m,(half*)l,(Meta*)meta,n,c,h,w,oh,ow);
 scatter<<<(n*c*h*w+255)/256,256,0,s>>>((half*)f,(Meta*)meta,(float*)acc,n,c,h*w,oh*ow);
 normalize<<<(n*c*oh*ow+255)/256,256,0,s>>>((float*)acc,(half*)out,(half*)cov,n,c,oh*ow);
 return cudaGetLastError();
}
struct Strides {long long n,c,h,w;};
__device__ float center_read(const half* x,Strides s,int n,int c,int y,int w){return __half2float(x[n*s.n+c*s.c+y*s.h+w*s.w]);}
__global__ void gather_kernel(const half* center,const half* coverage,const float* grid,const float* valid,half* out,int b,int c,int h,int w,int oh,int ow,Strides cs,Strides ss){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=b*2*c*h*w)return;
 int p=i%(h*w),ch=i/(h*w)%c,eye=i/(c*h*w)%2,batch=i/(2*c*h*w),q=(batch*2+eye)*h*w+p;
 float gx=grid[q*2],gy=grid[q*2+1];
 // Deployment grids are finite (invalid projections are encoded as 2).
 float x=((gx+1.f)*ow-1.f)*.5f,y=((gy+1.f)*oh-1.f)*.5f;
 int ix=(int)floorf(x),iy=(int)floorf(y);float sum=0.f,support=0.f;
 for(int j=0;j<4;++j){int dx=j%2,dy=j/2,sx=ix+dx,sy=iy+dy;
   float wt=(dx?x-ix:ix+1-x)*(dy?y-iy:iy+1-y);
   if(sx>=0&&sx<ow&&sy>=0&&sy<oh){
     sum+=center_read(center,cs,batch,ch,sy,sx)*wt;
     support+=center_read(coverage,ss,batch,0,sy,sx)*wt;
   }
 }float m=valid[q];support*=m;sum*=m;
 out[i]=__float2half_rn(support>0?sum:0.f);
}
__global__ void gather_pixel_kernel(const half* center,const half* coverage,const float* grid,const float* valid,half* out,int b,int c,int h,int w,int oh,int ow,Strides cs,Strides ss){
 int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=b*2*h*w)return;
 int p=q%(h*w),eye=q/(h*w)%2,batch=q/(2*h*w);
 float x=((grid[q*2]+1.f)*ow-1.f)*.5f,y=((grid[q*2+1]+1.f)*oh-1.f)*.5f;
 int ix=(int)floorf(x),iy=(int)floorf(y);float weights[4];bool inside[4];float support=0.f;
 for(int j=0;j<4;++j){int dx=j%2,dy=j/2,sx=ix+dx,sy=iy+dy;
   weights[j]=(dx?x-ix:ix+1-x)*(dy?y-iy:iy+1-y);
   inside[j]=sx>=0&&sx<ow&&sy>=0&&sy<oh;
   if(inside[j])support+=center_read(coverage,ss,batch,0,sy,sx)*weights[j];
 }
 float m=valid[q];support*=m;
 for(int ch=0;ch<c;++ch){float sum=0.f;
   for(int j=0;j<4;++j)if(inside[j])sum+=center_read(center,cs,batch,ch,iy+j/2,ix+j%2)*weights[j];
   sum*=m;out[((batch*2+eye)*c+ch)*h*w+p]=__float2half_rn(support>0?sum:0.f);
 }
}
extern "C" int scf_gather(void* c,void* s,void* g,void* m,void* out,int b,int channels,int h,int w,int oh,int ow,const long long* strides,int mode,void* stream){
 Strides cs{strides[0],strides[1],strides[2],strides[3]},ss{strides[4],strides[5],strides[6],strides[7]};
 if(mode==0)gather_kernel<<<(b*2*channels*h*w+255)/256,256,0,(cudaStream_t)stream>>>((half*)c,(half*)s,(float*)g,(float*)m,(half*)out,b,channels,h,w,oh,ow,cs,ss);
 else gather_pixel_kernel<<<(b*2*h*w+255)/256,256,0,(cudaStream_t)stream>>>((half*)c,(half*)s,(float*)g,(float*)m,(half*)out,b,channels,h,w,oh,ow,cs,ss);
 return cudaGetLastError();
}
