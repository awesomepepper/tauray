#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/epilogue/thread/linear_combination.h"
using H=cutlass::half_t;using L=cutlass::layout::TensorNHWC;

template<int Tile,bool Relu> int conv(void* ap,void* wp,void* bp,void* op,int n,int h,int w,int ci,int co,void* work,cudaStream_t stream){
  using Epi=typename std::conditional<Relu,
    cutlass::epilogue::thread::LinearCombinationRelu<H,4,float,H,cutlass::epilogue::thread::ScaleType::NoBetaScaling>,
    cutlass::epilogue::thread::LinearCombination<H,4,float,H,cutlass::epilogue::thread::ScaleType::NoBetaScaling>>::type;
  using TB=typename std::conditional<Tile==0,cutlass::gemm::GemmShape<256,32,32>,
           typename std::conditional<Tile==1,cutlass::gemm::GemmShape<256,64,32>,cutlass::gemm::GemmShape<128,64,64>>::type>::type;
  using Warp=typename std::conditional<Tile==0,cutlass::gemm::GemmShape<64,32,32>,
           typename std::conditional<Tile==1,cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<64,32,64>>::type>::type;
  using Kernel=typename cutlass::conv::kernel::DefaultConv2dFprop<H,L,H,L,H,L,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,cutlass::gemm::GemmShape<16,8,16>,
    Epi,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3,
    cutlass::arch::OpMultiplyAdd,cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;
  using Op=cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
  cutlass::Tensor4DCoord a(n,h,w,ci),b(co,3,3,ci),o(n,h,w,co);
  cutlass::conv::Conv2dProblemSize problem(a,b,{1,1,1,1},{1,1},{1,1},cutlass::conv::Mode::kCrossCorrelation,1);
  typename Op::Arguments args(problem,{(H*)ap,L::packed(a)},{(H*)wp,L::packed(b)},
    {(H*)bp,L(L::Stride(0))},{(H*)op,L::packed(o)},typename Epi::Params(H(1)));
  Op impl;auto status=impl.can_implement(args);if(status!=cutlass::Status::kSuccess)return 100+int(status);
  if(impl.get_workspace_size(args)>1024*1024)return 200;
  status=impl.initialize(args,work,stream);if(status!=cutlass::Status::kSuccess)return 300+int(status);
  status=impl.run(stream);if(status!=cutlass::Status::kSuccess)return 400+int(status);
  return int(cudaGetLastError());
}
extern "C" int scf_conv(void* a,void* w,void* b,void* o,int n,int h,int width,int ci,int co,int tile,int relu,void* workspace,void* stream){
  auto s=(cudaStream_t)stream;
  if(relu){if(tile==0)return conv<0,true>(a,w,b,o,n,h,width,ci,co,workspace,s);if(tile==1)return conv<1,true>(a,w,b,o,n,h,width,ci,co,workspace,s);return conv<2,true>(a,w,b,o,n,h,width,ci,co,workspace,s);}
  if(tile==0)return conv<0,false>(a,w,b,o,n,h,width,ci,co,workspace,s);if(tile==1)return conv<1,false>(a,w,b,o,n,h,width,ci,co,workspace,s);return conv<2,false>(a,w,b,o,n,h,width,ci,co,workspace,s);
}

struct Strides {long long s0,s1,s2,s3;};
__device__ float read(const float* x,Strides s,int e,int c,int y,int w){return x[e*s.s0+c*s.s1+y*s.s2+w*s.s3];}
__device__ float clean(float v){return isfinite(v)?v:0.f;}
// Explicit RN primitives retain the eager intermediate FP32 boundaries.
__device__ float pu_forward(float v,float scale){
  float out;
  if(v<=1.57945760e-06f)out=__fmul_rn(1.41283765e3f,v);
  else if(v<=3.22087631e-02f)out=__fadd_rn(__fmul_rn(1.64593172f,powf(v,4.31384981e-01f)),-2.94139609e-03f);
  else out=__fadd_rn(__fmul_rn(1.92653254e-01f,logf(__fadd_rn(v,6.26026094e-03f))),9.98620152e-01f);
  return __fmul_rn(out,scale);
}
__global__ void pack(const float* color,const float* albedo,const float* normal,const float* exposure,half* out,int h,int w,Strides cs,Strides as,Strides ns,float scale){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=18*h*w)return;
  int e=i/(9*h*w),c=i/(h*w)%9,p=i%(h*w),y=p/w,x=p%w;float v;
  if(c<3)v=pu_forward(__fmul_rn(read(color,cs,e,c,y,x),*exposure),scale);
  else if(c<6)v=fminf(fmaxf(clean(read(albedo,as,e,c-3,y,x)),0.f),1.f);
  else v=__fadd_rn(__fmul_rn(fminf(fmaxf(clean(read(normal,ns,e,c-6,y,x)),-1.f),1.f),.5f),.5f);
  out[i]=__float2half_rn(v);
}
__global__ void inverse(const half* in,const float* exposure,float* out,int total,float inv_scale,float inv_a,float inv_b,float inv_e,float power){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=total)return;
  float value=__half2float(in[i]);
  float x=__fmul_rn(value<0.f?0.f:value,inv_scale),v;
  if(x<=2.23151711e-03f)v=__fmul_rn(x,inv_a);
  else if(x<=3.70974749e-01f)v=powf(__fmul_rn(__fsub_rn(x,-2.94139609e-03f),inv_b),power);
  else v=__fsub_rn(expf(__fmul_rn(__fsub_rn(x,9.98620152e-01f),inv_e)),6.26026094e-03f);
  out[i]=__fdiv_rn(v,*exposure);
}
extern "C" int scf_pack(void* c,void* a,void* n,void* e,void* o,int h,int w,const long long* strides,float scale,void* stream){
  Strides cs{strides[0],strides[1],strides[2],strides[3]},as{strides[4],strides[5],strides[6],strides[7]},ns{strides[8],strides[9],strides[10],strides[11]};
  pack<<<(18*h*w+255)/256,256,0,(cudaStream_t)stream>>>((float*)c,(float*)a,(float*)n,(float*)e,(half*)o,h,w,cs,as,ns,scale);
  return int(cudaGetLastError());
}
extern "C" int scf_inverse(void* y,void* e,void* o,int total,float inv_scale,float inv_a,float inv_b,float inv_e,float power,void* stream){
  inverse<<<(total+255)/256,256,0,(cudaStream_t)stream>>>((half*)y,(float*)e,(float*)o,total,inv_scale,inv_a,inv_b,inv_e,power);
  return int(cudaGetLastError());
}
