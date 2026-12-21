#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
using U=unsigned;
using Scan=cub::BlockScan<int,256>;
using Sort=cub::BlockRadixSort<U,256,8,cub::NullType,5>;
union Scratch {
 struct {int hist[8][256]; typename Scan::TempStorage scan; int digit,before,total;} h;
 typename Sort::TempStorage sort;
 typename cub::BlockReduce<int,256>::TempStorage red;
};
template<int N,int FIRST> __device__ U kth(U (&v)[N],int &need,int &mass,Scratch& tmp){
 int t=threadIdx.x;
 U target=0,mask=0;
 #pragma unroll
 for (int shift=FIRST;shift>=0;shift-=8){
  #pragma unroll
  for(int i=0;i<8;i++) tmp.h.hist[i][t]=0;
  __syncthreads();
  #pragma unroll
  for(int i=0;i<N;i++){
   U x=v[i];
   if((x&mask)==target) atomicAdd(&tmp.h.hist[t>>5][(x>>shift)&255],1);
  }
  __syncthreads();
  int n=0;
  #pragma unroll
  for(int i=0;i<8;i++) n+=tmp.h.hist[i][255-t];
  int below;
  Scan(tmp.h.scan).ExclusiveSum(n,below);
  if(below<need && below+n>=need){
   tmp.h.digit=255-t;tmp.h.before=below;tmp.h.total=n;
  }
  __syncthreads();
  need-=tmp.h.before;mass=tmp.h.total;target|=U(tmp.h.digit)<<shift;
  mask|=U(255)<<shift;
  __syncthreads();
  if(mass==1)break;
 }
 // When only one prefix matches, recover that item's trailing bits.
 if(mass==1 && mask!=~0u){
  #pragma unroll
  for(int i=0;i<N;i++) if((v[i]&mask)==target) tmp.h.digit=v[i];
  __syncthreads();target=tmp.h.digit;__syncthreads();
 }
 return target;
}
extern "C" __global__ void merge2(const float* scores,const int* indices,const int* lens,int* out,const int* rankptr,const int* gate,int gs,int is,int os,void*,void*){
 if(!*gate)return;
 __shared__ Scratch tmp;
 int t=threadIdx.x,r=blockIdx.x,rank=*rankptr,len=lens[r];
 U all[16],id[8];
 #pragma unroll
 for(int i=0;i<8;i++){
  int j=t+256*i;int pos=indices[r*is+j];id[i]=pos;
  #pragma unroll
  for(int k=0;k<2;k++){
   float f=scores[r*gs+k*2048+j];
   U b=__float_as_uint(f);
   all[k*8+i]=(f>-__int_as_float(0x7f800000) && (k!=rank || (pos>=0 && pos<len))) ? (b^((b>>31)?0xffffffffU:0x80000000U)) : 0;
  }
 }
 int need=2048,mass=0;
 U cut=kth<16,24>(all,need,mass,tmp);
 int n0=0;
 if(cut!=0 && mass>1 && need<mass){
  #pragma unroll
  for(int i=0;i<8;i++) n0+=(all[i]==cut);
  int s=cub::BlockReduce<int,256>(tmp.red).Sum(n0);
  __syncthreads();if(t==0) tmp.h.digit=s;
  __syncthreads();n0=tmp.h.digit;__syncthreads();
 }else n0=0;
 int quota=rank==0?min(n0,need):max(0,need-n0);
 int count=rank==0?n0:mass-n0;
 U tie=0;
 if(cut && need<mass && quota>0 && quota<count){
  U keys[8];
  #pragma unroll
  for(int i=0;i<8;i++)keys[i]=(rank?all[8+i]:all[i])==cut?0xffffff-id[i]:0;
  int repeats=0;tie=kth<8,16>(keys,quota,repeats,tmp);
  // Repeated valid IDs with identical boundary scores still consume just quota positions.
  if(repeats>quota){
   int hits=0,prior;
   #pragma unroll
   for(int i=0;i<8;i++)hits+=(keys[i]==tie);
   Scan(tmp.h.scan).ExclusiveSum(hits,prior);
   __syncthreads();
   #pragma unroll
   for(int i=0;i<8;i++)if(keys[i]==tie && ++prior>quota)id[i]=0xfffff;
  }
 }else if(cut && need<mass && !quota) tie=0xffffffff;
 #pragma unroll
 for(int i=0;i<8;i++){
  U score=rank?all[8+i]:all[i];
  if(!score || score<cut || (score==cut && (0xffffff-id[i])<tie))id[i]=0xfffff;
 }
 __syncthreads();
 Sort(tmp.sort).SortBlockedToStriped(id,0,20);
 #pragma unroll
 for(int i=0;i<8;i++)out[r*os+t+256*i]=id[i]==0xfffff?-1:int(id[i]);
}
