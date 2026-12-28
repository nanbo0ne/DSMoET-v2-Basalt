// Only page misses wake the CPU; no host-side layer barrier on a hit.
// Single in-order CUDA stream, one outstanding request. Windows x64 + SM120.
#include <atomic>
#include <thread>
#include <chrono>
#include <immintrin.h>
struct alignas(64) Command {
 int layer,mask,id[6],abort;
 int pad[7];
 int requested;
 alignas(64) int ready[408];
};
static Command *hostQ,*gpuQ;
static U* gpuBounce;
static std::atomic<int> service_state{0};
static std::thread *service_thread;
extern "C" void push_tiles(unsigned char*,unsigned char *const*,unsigned char *const*,int,int,const int*,int,int*,int);
static void serve_missing(){
 while(service_state.load(std::memory_order_acquire)>=0){
  int state=service_state.load(std::memory_order_relaxed);
  if(!state){service_state.wait(0,std::memory_order_relaxed);continue;}
  std::atomic_ref<int> flag(hostQ->requested);
  if(flag.load(std::memory_order_acquire)==0){_mm_pause();continue;}
  const int i=hostQ->layer;
  if((unsigned)i>=43){hostQ->abort=2;flag.store(0,std::memory_order_release);continue;}
  auto &p=pool[i];
  bool ok=true;
  for(int e=0;e<6;e++)if(hostQ->mask&(1<<e)){
   int k=hostQ->id[e];if((unsigned)k>=256||p.tier[k]!=2)ok=false;
  }
  if(ok)push_tiles(bouncebuf,p.file,p.alt,(int)p.size,hostQ->mask,hostQ->id,workers,hostQ->ready,flag.load(std::memory_order_relaxed));
  else hostQ->abort=3;
  flag.store(0,std::memory_order_release);
 }
}
API start_demand(){
 if(service_thread||!nsave||!workers||!bouncebuf)return -36;
 CK(cudaHostAlloc(&hostQ,sizeof(Command),cudaHostAllocMapped));
 memset(hostQ,0,sizeof(Command));
 CK(cudaHostGetDevicePointer(&gpuQ,hostQ,0));
 CK(cudaHostGetDevicePointer(&gpuBounce,bouncebuf,0));
 service_state=0;service_thread=new std::thread(serve_missing);return 0;
}
API stop_demand(){
 if(service_thread){service_state=-1;service_state.notify_one();service_thread->join();delete service_thread;service_thread=nullptr;}
 return 0;
}
struct ActiveStep{
 ActiveStep(){if(service_thread){service_state.store(1,std::memory_order_release);service_state.notify_one();}}
 ~ActiveStep(){if(service_thread)service_state.store(0,std::memory_order_release);}
};
__device__ __forceinline__ void post_sys(int *ptr,int value){
 asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(ptr),"r"(value):"memory");
}
__device__ __forceinline__ int peek_sys(int *ptr){
 int v;asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(v):"l"(ptr):"memory");return v;
}
__device__ __forceinline__ unsigned long long tick_ns(){
 unsigned long long clock;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(clock));return clock;
}
static __device__ unsigned iter_stamp;
__global__ void choose_missing(U** table,int *ids,U *base,int n,int bytes,Dyn* ar,uint64_t *hits,Command *q,int layer,U *staging){
 int z[6];
 for(int e=0;e<6;e++)z[e]=table[ids[e]]?-1:-2;
 select_recent(&ar->recent,ids,z,n);
 if(threadIdx.x)return;
 int misses=0;
 for(int e=0;e<6;e++){
  ar->from[e]=z[e]>=32?staging+e*bytes:nullptr;
  ar->to[e]=z[e]<0?table[ids[e]]:z[e]>=64?one_time+e*bytes:base+(z[e]&31)*bytes;
  if(z[e]>=32)misses|=1<<e;
 }
 ar->need=misses;
 if(misses){
  if(peek_sys(&q->abort))return;
  *hits+=__popc(misses);
  volatile Command *v=q;
  v->layer=layer;v->mask=misses;
  for(int e=0;e<6;e++)v->id[e]=ids[e];
  unsigned s=++iter_stamp;
  if(!s)s=++iter_stamp;
  post_sys(&q->requested,(int)s);
 }
}
__global__ void await_transfer(Dyn *p,Command *q){
 if(!p->need||threadIdx.x)return;
 if(peek_sys(&q->abort))return;
 const unsigned long long begin=tick_ns();
 while(peek_sys(&q->requested)){
  __nanosleep(400);
  if(tick_ns()-begin>180000000ull){post_sys(&q->abort,1);return;}
 }
}



// Each 192 KiB tile transfers as soon as the CPU has finished it. The
// subsequent await_transfer prevents reusing the staging area too early.
__global__ void tile_load(Dyn *ar,int bytes,Command* q,const U *tags,const int *indices){
 const int e=blockIdx.y, tile=blockIdx.x;
 const uint4* src=(const uint4*)ar->from[e];
 if(!src || tile>=bytes/(192*1024))return;
 if(tags&&tags[indices[e]]==2){
   if(tile>=36)return;
   if(tile==0&&threadIdx.x==0)atomicAdd(&rare_saved,2555904ull);
 }
 __shared__ int failed;
 if(threadIdx.x==0){
   unsigned long long start=tick_ns();
   const int goal=(int)iter_stamp;
   failed=0;
   while(peek_sys(q->ready+e*68+tile)!=goal){
    __nanosleep(1600);
    if(tick_ns()-start>180000000ull || peek_sys(&q->abort)){
     post_sys(&q->abort,1);failed=1;break;
    }
   }
 }
 __syncthreads();if(failed)return;
 uint4* dst=(uint4*)ar->to[e];
 const int start=tile*(192*1024/16)+threadIdx.x;
 #pragma unroll 8
 for(int i=0;i<48;i++)dst[start+i*256]=src[start+i*256];
}
