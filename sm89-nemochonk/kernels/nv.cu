#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <fstream>
#include <cassert>
#include <random>
#include <string>
#define CK(x) do {auto rc=(x); if(rc!=cudaSuccess){fprintf(stderr,"%s %d %s\n",#x,__LINE__,cudaGetErrorString(rc));exit(2);}}while(0)
using U=unsigned;
constexpr int K=3072,N=131072;
__device__ __forceinline__ U hi(U c){
 U h=__byte_perm(0x39383736,0x3d3c3b3a,c&0x7777);
 U s=__byte_perm(0x80808080,0x80808080,c); // CUDA intrinsic masks sign selection, use PTX below
 asm("prmt.b32 %0,%1,%1,%2;":"=r"(s):"r"(0x80808080u),"r"(c));
 return h|((s<<1)&0x80808080);
}
__device__ __forceinline__ uint4 decode(const U *w,const uint4 *fb,int ix){
 U h=w[768+ix]; uint2 l=((const uint2*)w)[ix];
 if(!h) return fb[l.x];
 U x=hi(h),y=hi(h>>16);
 return make_uint4(__byte_perm(l.x,x,0x5140),__byte_perm(l.x,x,0x7362),__byte_perm(l.y,y,0x5140),__byte_perm(l.y,y,0x7362));
}
__global__ void unpack(const U *w,const uint4 *fb,uint4 *out){
 int j=threadIdx.x;
 for(;j<384;j+=blockDim.x){
  int t=(j<256?j%128*2+j/128:256+(j-256)%64*2+(j-256)/64);
  out[blockIdx.x*384+t]=decode(w+blockIdx.x*1152,fb,j);
 }
}
template<int M> __device__ __forceinline__ void primary(const U *__restrict__ w,const uint4 *__restrict__ fb,const uint4 *__restrict__ src,float *out){
 int t=threadIdx.x; int row=blockIdx.x;
 float acc[M]={};
 #pragma unroll
 for(int it=0;it<2;it++){
  if(it==1 && t>=64) break;
  uint4 q[2];
  #pragma unroll
  for(int k=0;k<2;k++)q[k]=decode(w+row*1152,fb,it*256+k*(128>>it)+t);
  #pragma unroll
  for(int b=0;b<M;b++){
   #pragma unroll
   for(int k=0;k<2;k++){
    uint4 v=src[b*384+it*256+2*t+k];
    #pragma unroll
    for(int j=0;j<4;j++){
     U a=((U*)&q[k])[j],x=((U*)&v)[j];
     acc[b]=__fmaf_rn(__uint_as_float(a<<16),__uint_as_float(x<<16),acc[b]);
     acc[b]=__fmaf_rn(__uint_as_float(a&0xffff0000),__uint_as_float(x&0xffff0000),acc[b]);
    }
   }
  }
 }
 __shared__ float sums[M][4];
 #pragma unroll
 for(int b=0;b<M;b++){
  #pragma unroll
  for(int i=1;i<32;i<<=1)acc[b]+=__shfl_xor_sync(~0,acc[b],i);
  if(!(t&31))sums[b][t>>5]=acc[b];
 }
 __syncthreads();
 if(t<M)out[t*N+row]=sums[t][0]+sums[t][1]+sums[t][2]+sums[t][3];
}
__device__ __forceinline__ U hf(U c){
 U h=__byte_perm(0x3e3c3800,0x46444240,c&0x7777); U s;
 asm("prmt.b32 %0,%1,%1,%2;":"=r"(s):"r"(0x80808080u),"r"(c));
 return h|((s<<1)&0x80808080);
}
extern "C" __global__ void draft(const U* __restrict__ w,const uint4* __restrict__ x,__nv_bfloat16* out){
 int row=blockIdx.x,t=threadIdx.x;
 const U *p=w+row*432;
 uint2 q=((const uint2*)p)[t];
 float sc=float(((const __nv_fp8_e4m3*)(p+384))[t])*(1.f/2048.f);
 float a=0;
 #pragma unroll
 for(int k=0;k<2;k++){
  U bits= k?q.y:q.x;uint4 v=x[t*2+k];
  #pragma unroll
  for(int j=0;j<2;j++){
   U h=hf(bits>>(16*j));
   #pragma unroll
   for(int l=0;l<4;l++){
    U b=((U*)&v)[j*2+l/2];
    float val=__half2float(__ushort_as_half(((h>>(l*8))&255)<<8));
    a=__fmaf_rn(val,__uint_as_float((l&1)?(b&0xffff0000):(b<<16)),a);
   }
  }
 }
 a*=sc;
 #pragma unroll
 for(int i=1;i<32;i<<=1)a+=__shfl_xor_sync(~0,a,i);
 __shared__ float sum[6];
 if(!(t&31))sum[t>>5]=a;
 __syncthreads();
 if(t==0)out[row]=sum[0]+sum[1]+sum[2]+sum[3]+sum[4]+sum[5];
}
extern "C" __global__ void main1(const U*w,const uint4*fb,const uint4*x,float*out){primary<1>(w,fb,x,out);}
extern "C" __global__ void main2(const U*w,const uint4*fb,const uint4*x,float*out){primary<2>(w,fb,x,out);}
extern "C" __global__ void main3(const U*w,const uint4*fb,const uint4*x,float*out){primary<3>(w,fb,x,out);}
extern "C" __global__ void main4(const U*w,const uint4*fb,const uint4*x,float*out){primary<4>(w,fb,x,out);}
