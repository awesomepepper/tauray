#include <cuda_runtime.h>
#include <cmath>
struct V4 {float x[4];};
struct S {long long d[5],r[5],f[3];};
__device__ V4 mul(const float* m,V4 v){V4 o;for(int i=0;i<4;++i)o.x[i]=((m[i*4]*v.x[0]+m[i*4+1]*v.x[1])+m[i*4+2]*v.x[2])+m[i*4+3]*v.x[3];return o;}
__global__ void geometry(const float* d,const float* ip,const float* iv,const float* cp,const float* cv,const float* raw,const float* fc,float* grid,float* valid,float* zout,int h,int w,S s){
 int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=2*h*w)return;
 int eye=q/(h*w),y=q%(h*w)/w,x=q%w;float depth=d[eye*s.d[1]+y*s.d[3]+x*s.d[4]];
 bool ok=isfinite(depth)&&depth>=0&&depth<1;
 V4 clip{{raw[eye*s.r[1]+y*s.r[3]+x*s.r[4]],raw[eye*s.r[1]+s.r[2]+y*s.r[3]+x*s.r[4]],ok?depth:0.f,1.f}};
 V4 view=mul(ip+eye*16,clip);float den=view.x[3];
 for(int j=0;j<4;++j)ok=ok&&isfinite(view.x[j]);ok=ok&&fabsf(den)>1e-8f;
 float linear=-view.x[2]/(fabsf(den)>1e-8f?den:1.f);linear=(ok&&linear>0)?linear:0;
 ok=ok&&linear>0;V4 f;for(int j=0;j<4;++j)f.x[j]=fc[j*s.f[0]+y*s.f[1]+x*s.f[2]];
 V4 ray=mul(ip+eye*16,f);float rd=ray.x[3];ok=ok&&fabsf(rd)>1e-8f;
 for(int j=0;j<3;++j)ray.x[j]/=(fabsf(rd)>1e-8f?rd:1.f);
 float rz=-ray.x[2];ok=ok&&rz>1e-8f;
 V4 pos;for(int j=0;j<3;++j)pos.x[j]=(ray.x[j]*linear)/fmaxf(rz,1e-8f);pos.x[3]=1;
 V4 world=mul(iv+eye*16,pos),center=mul(cv,world),proj=mul(cp,center);den=proj.x[3];
 float z=-center.x[2];V4 ndc;for(int j=0;j<3;++j){ndc.x[j]=proj.x[j]/(fabsf(den)>1e-8f?den:1.f);ok=ok&&isfinite(ndc.x[j]);}
 ok=ok&&den>1e-8f&&z>0&&ndc.x[2]>=0&&ndc.x[2]<=1&&fabsf(ndc.x[0])<=1&&fabsf(ndc.x[1])<=1;
 grid[q*2]=ok?ndc.x[0]:2;grid[q*2+1]=ok?-ndc.x[1]:2;valid[q]=ok?1:0;zout[q]=ok?z:0;
}
extern "C" int scf_geometry(void* d,void* ip,void* iv,void* cp,void* cv,void* raw,void* fc,void* grid,void* valid,void* z,int h,int w,const long long* strides,void* stream){
 S s;for(int j=0;j<5;++j){s.d[j]=strides[j];s.r[j]=strides[j+5];}for(int j=0;j<3;++j)s.f[j]=strides[j+10];
 geometry<<<(2*h*w+255)/256,256,0,(cudaStream_t)stream>>>((float*)d,(float*)ip,(float*)iv,(float*)cp,(float*)cv,(float*)raw,(float*)fc,(float*)grid,(float*)valid,(float*)z,h,w,s);
 return cudaGetLastError();
}
