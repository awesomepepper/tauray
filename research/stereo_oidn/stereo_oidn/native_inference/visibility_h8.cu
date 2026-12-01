// H8 by default, or H16 via build defines: sample raw pixels at s*x+s/2.
// Only sampling stride changes; the original one-pixel surface footprint does not.
// Independent fused implementation of sparse_confidence. No fastMath.
#ifndef SCF_VIS_SCALE
#define SCF_VIS_SCALE 8
#endif
#ifndef SCF_VIS_ENTRY
#define SCF_VIS_ENTRY scf_confidence_h8
#endif
#include <cuda_runtime.h>
#include <cmath>
#ifndef SCF_VIS_THREADS
#define SCF_VIS_THREADS 128
#endif
struct V4 { double x[4]; };
struct W {float x,y,z,fp;bool valid;};
struct S {long long n,c,h,w;};
__device__ V4 transform(const double* m,V4 q){
 V4 v;
 for(int i=0;i<4;++i)v.x[i]=((m[4*i]*q.x[0]+m[4*i+1]*q.x[1])+m[4*i+2]*q.x[2])+m[4*i+3]*q.x[3];
 return v;
}
__device__ V4 point(float d,double x,double y,const double* ip,const double* iv,int h,int w){
 V4 v=transform(ip,V4{{(x+.5)/w*2.-1.,1.-(y+.5)/h*2.,(double)d,1.}});
 double den=fabs(v.x[3])>1e-12?v.x[3]:1.;
 for(int i=0;i<4;++i)v.x[i]/=den;
 v=transform(iv,v);den=fabs(v.x[3])>1e-12?v.x[3]:1.;
 for(int i=0;i<3;++i)v.x[i]/=den;
 return v;
}
__device__ W world_full(float d,int x,int y,const double* ip,const double* iv,int h,int w){
 V4 a=point(d,x,y,ip,iv,h,w),b=point(d,x+1,y,ip,iv,h,w),c=point(d,x,y+1,ip,iv,h,w);
 double s1=0,s2=0;
 for(int i=0;i<3;++i){double u=b.x[i]-a.x[i],v=c.x[i]-a.x[i];s1+=u*u;s2+=v*v;}
 double f1=sqrt(s1),f2=sqrt(s2),fp=(isnan(f1)||isnan(f2))?NAN:fmax(f1,f2);
 bool valid=isfinite(d)&&d>=0&&d<1&&isfinite(a.x[0])&&isfinite(a.x[1])&&isfinite(a.x[2])&&isfinite(fp)&&fp>1e-10;
 return W{(float)a.x[0],(float)a.x[1],(float)a.x[2],(float)fp,valid};
}
// Diagnostic reciprocal specialization, independently quality-gated.
__device__ V4 point_fast(float d,double x,double y,const double* ip,const double* iv,int h,int w){
 V4 v=transform(ip,V4{{(x+.5)/w*2.-1.,1.-(y+.5)/h*2.,(double)d,1.}});
 double reciprocal=1./v.x[3];
 for(int k=0;k<3;++k)v.x[k]*=reciprocal;v.x[3]=1.;
 return transform(iv,v);
}
// Guarded analytic pixel footprint for affine views and perspective inverses.
// Position arithmetic remains identical; general matrices use the full path.
__device__ W world(float d,int x,int y,const double* ip,const double* iv,int h,int w,double footprint){
 double den=ip[14]*(double)d+ip[15];
 if(!isfinite(footprint)||!(fabs(den)>1e-12))
   return world_full(d,x,y,ip,iv,h,w);
 V4 a=point_fast(d,x,y,ip,iv,h,w);double fp=footprint/fabs(den);
 bool valid=isfinite(d)&&d>=0&&d<1&&isfinite(a.x[0])&&isfinite(a.x[1])&&isfinite(a.x[2])&&isfinite(fp)&&fp>1e-10;
 return W{(float)a.x[0],(float)a.x[1],(float)a.x[2],(float)fp,valid};
}
template<typename T> __device__ T load(const T* p,S s,int e,int c,int y,int x){return p[e*s.n+c*s.c+y*s.h+x*s.w];}
__global__ void confidence(const float* depth,const float* normal,const float* material,const int* key,const double* ip,const double* iv,const double* pv,float* out,int h,int w,S ds,S ns,S ms,S ks){
 __shared__ double footprint[2];
 if(threadIdx.x<2){int eye=threadIdx.x;const double* a=ip+eye*16;const double* b=iv+eye*16;
   double sx=0,sy=0;
   for(int k=0;k<3;++k){double dx=((b[k*4]*a[0]+b[k*4+1]*a[4])+b[k*4+2]*a[8])*(2./w);double dy=((b[k*4]*a[1]+b[k*4+1]*a[5])+b[k*4+2]*a[9])*(-2./h);sx+=dx*dx;sy+=dy*dy;}
   footprint[eye]=(a[12]==0&&a[13]==0&&b[12]==0&&b[13]==0&&b[14]==0&&b[15]==1)?fmax(sqrt(sx),sqrt(sy)):NAN;
 }
 __syncthreads();
 int n=blockIdx.x*blockDim.x+threadIdx.x,hh=h/SCF_VIS_SCALE,ww=w/SCF_VIS_SCALE,hw=hh*ww;if(n>=2*hw)return;
 int target=n/hw,source=1-target,x=(n%ww)*SCF_VIS_SCALE+SCF_VIS_SCALE/2,y=(n%hw/ww)*SCF_VIS_SCALE+SCF_VIS_SCALE/2;
 W tw=world(load(depth,ds,target,0,y,x),x,y,ip+target*16,iv+target*16,h,w,footprint[target]);
 out[n]=0;if(!tw.valid)return;
 V4 clip=transform(pv+source*16,V4{{tw.x,tw.y,tw.z,1.}});
 double den=clip.x[3];if(!(den>0&&isfinite(den)))return;
 for(int i=0;i<3;++i)if(!isfinite(clip.x[i]))return;
 double xd=clip.x[0]/den,yd=clip.x[1]/den,zd=clip.x[2]/den;
 if(!(fabs(xd)<=1&&fabs(yd)<=1&&zd>=0&&zd<=1))return;
 double px=(xd*.5+.5)*w,py=(1-(yd*.5+.5))*h;
 int bx=(int)floor(px-.5),by=(int)floor(py-.5);double fx=px-(bx+.5),fy=py-(by+.5);
 float tn[3];float norm=0;
 for(int k=0;k<3;++k){tn[k]=load(normal,ns,target,k,y,x);norm+=tn[k]*tn[k];}
 norm=sqrtf(norm);if(!(norm>1e-8))return;
 for(int k=0;k<3;++k)tn[k]/=fmaxf(norm,1e-12f);
 float rough0=load(material,ms,target,1,y,x),tolerance=fmaxf(1.5f*tw.fp,1e-8f),total=0;
 for(int j=0;j<4;++j){int dx=j%2,dy=j/2,sx=bx+dx,sy=by+dy;if(sx<0||sx>=w||sy<0||sy>=h)continue;
   if(load(key,ks,source,0,sy,sx)!=load(key,ks,target,0,y,x)||load(key,ks,source,1,sy,sx)!=load(key,ks,target,1,y,x))continue;
   W sw=world(load(depth,ds,source,0,sy,sx),sx,sy,ip+source*16,iv+source*16,h,w,footprint[source]);if(!sw.valid)continue;
   float sn[3],sl=0;for(int k=0;k<3;++k){sn[k]=load(normal,ns,source,k,sy,sx);sl+=sn[k]*sn[k];}
   sl=sqrtf(sl);if(!(sl>1e-8))continue;
   float dot=0;for(int k=0;k<3;++k)dot+=tn[k]*(sn[k]/fmaxf(sl,1e-12f));
   float rough=fabsf(load(material,ms,source,1,sy,sx)-rough0);
   float ax=sw.x-tw.x,ay=sw.y-tw.y,az=sw.z-tw.z,delta=sqrtf((ax*ax+ay*ay)+az*az);
   if(!(dot>=.95f&&rough<=.10f&&delta<=tolerance))continue;
   float quality=fminf(fmaxf((dot-.95f)/.05f,0.f),1.f)*fminf(fmaxf(1.f-rough/.10f,0.f),1.f)*expf(-delta/tolerance);
   float weight=(float)((dx?fx:1-fx)*(dy?fy:1-fy));weight=fminf(fmaxf(weight,0.f),1.f);
   total+=weight*quality;
 }out[n]=total;
}
extern "C" int SCF_VIS_ENTRY(void* depth,void* normal,void* material,void* key,void* ip,void* iv,void* pv,void* out,int h,int w,const long long* strides,void* stream){
 S ds{strides[0],strides[1],strides[2],strides[3]},ns{strides[4],strides[5],strides[6],strides[7]},ms{strides[8],strides[9],strides[10],strides[11]},ks{strides[12],strides[13],strides[14],strides[15]};
 int size=2*(h/SCF_VIS_SCALE)*(w/SCF_VIS_SCALE);
 confidence<<<(size+SCF_VIS_THREADS-1)/SCF_VIS_THREADS,SCF_VIS_THREADS,0,(cudaStream_t)stream>>>((float*)depth,(float*)normal,(float*)material,(int*)key,(double*)ip,(double*)iv,(double*)pv,(float*)out,h,w,ds,ns,ms,ks);
 return cudaGetLastError();
}
