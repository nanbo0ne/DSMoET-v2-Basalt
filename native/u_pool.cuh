// Expert-granular residency. 0 = device, 1 = pinned mapped, 2 = file-backed.
struct Pool{
 U *gpu,*pin,*gpuPin,*file[256],*a[256],**lookup;
 U *wide,*tag,*alt[256]; int nx;
 int mode,ng,np,slot[256],tier[256];size_t size;
} pool[43];
static uint64_t traffic[3], *zc_hits;
static __device__ unsigned long long rare_saved;
static int strategy=0;
static cudaEvent_t ready;
API set_mode(int m){strategy=m;return 0;}
#include "u_rec.cuh"
API pool_init(int i,int ty,size_t b,int*map,U*file){
 if(i<0||i>=43||b!=(ty==39?13369344:9633792)||!(ty==39||ty==18))return -11;
 type[i]=ty;blob[i]=b;
 Pool& p=pool[i];p.size=b;
 if(!zc_hits){
  CK(cudaMalloc(&zc_hits,43*8));CK(cudaMemset(zc_hits,0,43*8));
  CK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
 }
 U z[256]={};bool rare=false;
 for(int k=0;k<256;k++){
  // A mixed layer is contiguous in expert-ID order. Pointer tables let
  // both grouped prefill and the tile service use it without a second pack.
  if(file){
   p.file[k]=file;
   if(map[k]==4)p.alt[k]=file;
   file+=map[k]==4?7077888:(map[k]==3?13369344:b);
  }
  if(map[k]==4){if(ty!=18)return -111;rare=true;z[k]=2;map[k]=2;}
  if(map[k]==3){
   if(ty!=18)return -82;
   p.slot[k]=p.nx++;p.tier[k]=0;z[k]=1;continue;
  }
  int mode=p.tier[k]=map[k];
  if(mode==0)p.slot[k]=p.ng++;
  else if(mode==1)p.slot[k]=p.np++;
  else if(mode!=2)return -10;
  p.mode=std::max(p.mode,mode);
 }
 if(p.mode==2&&(!file||p.np))return -16;
 if(p.nx||rare){
  if(p.nx){CK(cudaMalloc(&p.wide,(size_t)13369344*p.nx));}CK(cudaMalloc(&p.tag,256));CK(cudaMemcpy(p.tag,z,256,cudaMemcpyHostToDevice));
 }
 if(p.ng)CK(cudaMalloc(&p.gpu,b*p.ng));
 if(p.np){
  CK(cudaHostAlloc(&p.pin,b*p.np,cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer(&p.gpuPin,p.pin,0));
 }
 for(int k=0;k<256;k++){
  p.a[k]=map[k]==3?p.wide+(size_t)13369344*p.slot[k]:map[k]==0?p.gpu+b*p.slot[k]:map[k]==1?p.gpuPin+b*p.slot[k]:nullptr;
 }
 if(int ret=allocate_cache(i,p.mode,b))return ret;
 CK(cudaMalloc(&p.lookup,256*8));
 CK(cudaMemcpy(p.lookup,p.a,256*8,cudaMemcpyHostToDevice));
 return 0;
}
API pool_put(int i,int e,U*data){
 Pool& p=pool[i];int s=p.slot[e];
 if(!p.tier[e]){CK(cudaMemcpy(p.gpu+p.size*s,data,p.size,cudaMemcpyHostToDevice));}
 else if(p.tier[e]==1)memcpy(p.pin+p.size*s,data,p.size);
 else return -17;
 return 0;
}
__global__ void move_pinned(U **table,int *ids,U*pin,size_t cap,U *stage,int bytes,uint64_t *hits){
 int e=blockIdx.y;U *src=table[ids[e]];
 if((uintptr_t)src-(uintptr_t)pin>=cap)return;
 if(!blockIdx.x&&!threadIdx.x)atomicAdd((unsigned long long*)hits,1ull);
 uint4 *dst=(uint4*)(stage+e*bytes),*p=(uint4*)src;
 for(int j=threadIdx.x+blockIdx.x*256;j<bytes/16;j+=gridDim.x*256)dst[j]=p[j];
}
struct Expert{
 U **table,*pin,*staged;size_t cap;
 U *chosen[6]; Dyn* device; U *tag; int layer;
 __device__ __forceinline__ U* get(int id,int e,unsigned bytes)const{
  if(device)return device->to[e];
  if(chosen[0])return chosen[e];
  U *p=table[id];
  return (!p||((uintptr_t)p-(uintptr_t)pin<cap))?staged+bytes*e:p;
 }
};
API traffic_read(uint64_t *t,int reset){
 uint64_t z[43]={};
 CK(cudaMemcpy(z,zc_hits,43*8,cudaMemcpyDeviceToHost));
 t[0]=traffic[0];t[1]=traffic[1];t[2]=traffic[2];
 for(int i=0;i<43;i++)t[pool[i].mode==2?2:1]+=z[i]*blob[i];
 unsigned long long saved=0;CK(cudaMemcpyFromSymbol(&saved,rare_saved,8)); if(saved>t[2])return -113;t[2]-=saved;
 if(reset){saved=0;CK(cudaMemcpyToSymbol(rare_saved,&saved,8));memset(traffic,0,sizeof(traffic));CK(cudaMemset(zc_hits,0,43*8));}
 return 0;
}

