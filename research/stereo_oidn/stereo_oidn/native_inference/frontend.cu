#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
struct Strides {long long n,c,h,w;};
__device__ float rd(const float* x,Strides s,int e,int c,int y,int w){return x[e*s.n+c*s.c+y*s.h+w*s.w];}
__device__ float clean_color(float x){return !isfinite(x)||x<=0.f?0.f:x;}
// Input color has already passed the unchanged clean-color policy.
template<bool raw=false>
__global__ void bins_kernel(const float* x,Strides s,float* bins,int h,int w){
  int bin=blockIdx.x,eye=blockIdx.y,t=threadIdx.x,bw=w/16;
  int y=(bin/bw)*16+t/16,px=(bin%bw)*16+t%16;
  float r=rd(x,s,eye,0,y,px),g=rd(x,s,eye,1,y,px),b=rd(x,s,eye,2,y,px);
  if(raw){r=clean_color(r);g=clean_color(g);b=clean_color(b);}
  float l=__fadd_rn(__fadd_rn(__fmul_rn(r,.212671f),__fmul_rn(g,.715160f)),__fmul_rn(b,.072169f));
  __shared__ float sum[256];sum[t]=l;__syncthreads();
  for(int d=128;d;d/=2){if(t<d)sum[t]+=sum[t+d];__syncthreads();}
  if(t==0)bins[eye*(h/16)*bw+bin]=sum[0]/256.f;
}
__global__ void reduce_kernel(const float* bins,float* eyes,int n){
  int eye=blockIdx.x,t=threadIdx.x;float s=0;int c=0;
  for(int i=t;i<n;i+=256){float v=bins[eye*n+i];if(v>1e-8f){s+=log2f(v);++c;}}
  __shared__ float sums[256];__shared__ int counts[256];sums[t]=s;counts[t]=c;__syncthreads();
  for(int d=128;d;d/=2){if(t<d){sums[t]+=sums[t+d];counts[t]+=counts[t+d];}__syncthreads();}
  if(t==0)eyes[eye]=counts[0]>0?.18f/exp2f(sums[0]/counts[0]):1.f;
}
__global__ void shared_kernel(const float* eyes,float* out){*out=expf((logf(eyes[0])+logf(eyes[1]))*.5f);}
extern "C" int exposure(void* x,void* bins,void* eyes,void* out,int h,int w,const long long* st,void* stream){
  auto s=(cudaStream_t)stream;int n=(h/16)*(w/16);Strides strides{st[0],st[1],st[2],st[3]};
  bins_kernel<false><<<dim3(n,2),256,0,s>>>((float*)x,strides,(float*)bins,h,w);
  reduce_kernel<<<2,256,0,s>>>((float*)bins,(float*)eyes,n);shared_kernel<<<1,1,0,s>>>((float*)eyes,(float*)out);
  return cudaGetLastError();
}
__device__ float clean(float x){return isfinite(x)?x:0.f;}
__device__ float pu(float v,float scale){
  float o;
  if(v<=1.57945760e-06f)o=__fmul_rn(1.41283765e3f,v);
  else if(v<=3.22087631e-02f)o=__fadd_rn(__fmul_rn(1.64593172f,powf(v,4.31384981e-01f)),-2.94139609e-03f);
  else o=__fadd_rn(__fmul_rn(1.92653254e-01f,logf(__fadd_rn(v,6.26026094e-03f))),9.98620152e-01f);
  return __fmul_rn(o,scale);
}
// Pixel-oriented reads, subgroup transpose to packed NHWC16. Nine meaningful
// channels plus exact zero padding, accepted by zero-padded first-layer weights.
template<bool raw=false>
__global__ void pack_kernel(const float* color,const float* alb,const float* norm,const float* ex,half* out,int h,int w,Strides cs,Strides as,Strides ns,float scale,int pc){
  int pix=blockIdx.x*blockDim.x+threadIdx.x,total=2*h*w;
  int eye=pix/(h*w),p=pix%(h*w),y=p/w,x=p%w;
  float v[16]={};
  if(pix<total){
    for(int c=0;c<3;++c){float col=rd(color,cs,eye,c,y,x);if(raw)col=clean_color(col);v[c]=pu(__fmul_rn(col,*ex),scale);
      v[c+3]=fminf(fmaxf(clean(rd(alb,as,eye,c,y,x)),0.f),1.f);
      v[c+6]=__fadd_rn(__fmul_rn(fminf(fmaxf(clean(rd(norm,ns,eye,c,y,x)),-1.f),1.f),.5f),.5f);}
  }
  int lane=threadIdx.x%32,warpbase=(pix/32)*32;
  // Generic 9/16-channel warp transpose; each store is contiguous across lanes.
  for(int q=lane;q<32*pc;q+=32){
    int src=q/pc,c=q%pc;float val=0;
    #pragma unroll
    for(int k=0;k<9;++k){float z=__shfl_sync(0xffffffff,v[k],src);if(c==k)val=z;}
    if(warpbase+src<total)out[warpbase*pc+q]=__float2half_rn(val);
  }
}
extern "C" int pack(void* c,void* a,void* n,void* e,void* out,int h,int w,const long long* st,float scale,int pc,void* stream){
  Strides cs{st[0],st[1],st[2],st[3]},as{st[4],st[5],st[6],st[7]},ns{st[8],st[9],st[10],st[11]};
  pack_kernel<false><<<(2*h*w+255)/256,256,0,(cudaStream_t)stream>>>((float*)c,(float*)a,(float*)n,(float*)e,(half*)out,h,w,cs,as,ns,scale,pc);
  return cudaGetLastError();
}

// Opt-in raw-input entry points: identical cleaning at both consumers, no
// separate full-frame clean-color allocation or pass. No fastMath.
extern "C" int exposure_raw(void* x,void* bins,void* eyes,void* out,int h,int w,const long long* st,void* stream){
  auto s=(cudaStream_t)stream;int n=(h/16)*(w/16);Strides strides{st[0],st[1],st[2],st[3]};
  bins_kernel<true><<<dim3(n,2),256,0,s>>>((float*)x,strides,(float*)bins,h,w);
  reduce_kernel<<<2,256,0,s>>>((float*)bins,(float*)eyes,n);shared_kernel<<<1,1,0,s>>>((float*)eyes,(float*)out);
  return cudaGetLastError();
}
extern "C" int pack_raw(void* c,void* a,void* n,void* e,void* out,int h,int w,const long long* st,float scale,int pc,void* stream){
  Strides cs{st[0],st[1],st[2],st[3]},as{st[4],st[5],st[6],st[7]},ns{st[8],st[9],st[10],st[11]};
  pack_kernel<true><<<(2*h*w+255)/256,256,0,(cudaStream_t)stream>>>((float*)c,(float*)a,(float*)n,(float*)e,(half*)out,h,w,cs,as,ns,scale,pc);
  return cudaGetLastError();
}
