// Reserve limited per-layer space for recent cold experts. No eviction writeback:
// the authoritative copy for each replaceable entry always stays in host RAM.
struct Recency {
 int tag[32],stamp[32],clock;
 __host__ __device__ void choose(int *ids,int *z,int count){
  ++clock;
  for(int e=0;e<6;e++){
    if(z[e]==-1)continue;
    for(int j=0;j<count;j++)if(tag[j]==ids[e]+1){stamp[j]=clock;z[e]=j;break;}
  }
  for(int e=0;e<6;e++){
   if(z[e]!=-2)continue;
   int u=0;
   for(int j=1;j<count;j++)if(stamp[j]<stamp[u])u=j;
   tag[u]=ids[e]+1;stamp[u]=clock;z[e]=u+32;
  }
 }
};
struct Dyn{
 Recency recent; int need;
 U *from[6],*to[6];
};
struct Area{
 int count;
 Recency rec;
 Dyn *gpu;
 U *base;
} extra[43];
static int nsave;
static __device__ U *one_time;
API cache_count(int count){
 if(count<1||count>32||!stage)return -31;
 CK(cudaMemcpyToSymbol(one_time,&stage,sizeof(U*)));
 nsave=count;return 0;
}
static int allocate_cache(int i,int mode,size_t b){
 auto& a=extra[i];
 if(!mode||nsave==0)return 0;
 if(mode){CK(cudaMalloc(&a.gpu,sizeof(Dyn)));CK(cudaMemset(a.gpu,0,sizeof(Dyn)));}
 a.count=nsave;
 CK(cudaMalloc(&a.base,a.count*b));return 0;
}
#include "u_warp.cuh"
template<bool ReadOnly>__global__ void choose_cold(U** table,int *ids,U *pin,size_t cap,U *base,int n,int bytes,Dyn* ar,uint64_t *hits){
 int z[6];
 for(int e=0;e<6;e++){
  bool inside=(uintptr_t)table[ids[e]]-(uintptr_t)pin<cap;z[e]=(ReadOnly?!inside:inside)?-2:-1;
 }
 select_recent(&ar->recent,ids,z,n);
 if(threadIdx.x)return;
 int misses=0;
 for(int e=0;e<6;e++){
  ar->from[e]=z[e]>=32?table[ids[e]]:nullptr;
  ar->to[e]=z[e]<0?table[ids[e]]:z[e]>=64?one_time+e*bytes:base+(z[e]&31)*bytes;
  misses+=z[e]>=32;
 }
 *hits+=misses;
}
__global__ void fill_cold(Dyn *ar,int bytes){
 int e=blockIdx.y;
 uint4 *p=(uint4*)ar->from[e];if(!p)return;
 uint4 *dst=(uint4*)ar->to[e];
 for(int j=threadIdx.x+blockIdx.x*256;j<bytes/16;j+=gridDim.x*256)dst[j]=p[j];
}
static U *embedding_source;
API set_emb(U* p){embedding_source=p;return 0;}

