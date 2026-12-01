#include <cuda_runtime.h>
#include <cmath>
struct Strides {long long n,c,h,w;};
__global__ void writeback(const float* src,float* dst,int* flag,const int* camera_info,int h,int w,Strides ss,Strides ds){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i==0 && camera_info && *camera_info)atomicOr(flag,2);
 if(i>=6*h*w)return;
 int c=i%3,p=i/3,e=p/(h*w),y=(p/w)%h,x=p%w;
 float v=src[e*ss.n+c*ss.c+y*ss.h+x*ss.w];
 if(!isfinite(v))atomicOr(flag,1);
 dst[e*ds.n+c*ds.c+y*ds.h+x*ds.w]=v;
}
extern "C" int scf_writeback(void* src,void* dst,void* flag,void* info,int h,int w,const long long* st,void* stream){
 auto s=(cudaStream_t)stream;auto err=cudaMemsetAsync(flag,0,sizeof(int),s);if(err)return err;
 Strides ss{st[0],st[1],st[2],st[3]},ds{st[4],st[5],st[6],st[7]};
 writeback<<<(6*h*w+255)/256,256,0,s>>>((float*)src,(float*)dst,(int*)flag,(int*)info,h,w,ss,ds);
 return cudaGetLastError();
}
