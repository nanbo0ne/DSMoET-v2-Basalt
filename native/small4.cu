// Local DeepSeek4 adapter. Linked against unmodified Basalt kernels.
#include "iq_kernels_quant.cuh"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include <cstdio>
#include <cstring>
#include <exception>
#include <algorithm>
using namespace basalt::kernels;
using U=unsigned char;
using B=uint16_t;
using F=float;
#define API extern "C" __declspec(dllexport) int
#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"CUDA %d: %s\n",__LINE__,cudaGetErrorString(err));return (int)err;}}while(0)
static cudaStream_t st,fetch_st;
static cudaEvent_t split_event,join_event;
static int overlap;
API overlap_mode(int v){
 overlap=v;
 if(v&&!fetch_st){
  CK(cudaStreamCreateWithFlags(&fetch_st,cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&split_event,cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&join_event,cudaEventDisableTiming));
 }
 return 0;
}
static U* D;
static U* layers[43];
static int type[43],host[43];
static size_t blob[43];
static U *stage;
static U *bouncebuf;
static int workers;
extern "C" void bounce(U*,const U*,int,int);
API set_workers(int n){
 if(n<0||n>8)return -14;
 if(n>0&&!bouncebuf){CK(cudaMallocHost(&bouncebuf,6*13369344));}
 workers=n;return 0;
}
static int *sel,*cpuids;
static F *H,*buf,*Z,*C,*W,*K,*A,*S,*probs,*ones;
static block_q8_1 *qin,*qmid;
struct Weights{
 F *af,*as,*ab,*ff,*fs,*fb,*an,*fn,*qn,*kn,*sink,*bias,*ape,*cn;
 B *qa,*qb,*kv,*oa,*ob,*ck,*cg,*gate,*sg,*su,*sd;
 int *table;
} L[43];
struct Global{B *emb,*out;F *norm,*hf,*hs,*hb;} G;
static_assert(sizeof(Weights)==26*8);
__global__ void fill(F *x){x[threadIdx.x]=1;}
API init(size_t dense){
 CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
 CK(cudaMalloc(&D,dense));CK(cudaMalloc(&H,16384*4));CK(cudaMalloc(&buf,8<<20));
 CK(cudaMalloc(&Z,129280*4));CK(cudaMalloc(&C,24*4));CK(cudaMalloc(&W,4096*4));
 CK(cudaMalloc(&stage,6*13369344));CK(cudaMalloc(&sel,6*4));CK(cudaMallocHost(&cpuids,6*4));
 CK(cudaMalloc(&qin,4096*2));CK(cudaMalloc(&qmid,6*2048*2));
 CK(cudaMalloc(&K,43*640*512*4));CK(cudaMalloc(&probs,64*8320*4));CK(cudaMalloc(&ones,512*4));
 CK(cudaMalloc(&A,43*128*1024*4));CK(cudaMalloc(&S,43*128*1024*4));
 fill<<<1,512,0,st>>>(ones);CK(cudaStreamSynchronize(st));return 0;
}
API allocate(int i,int ty,int cpu,size_t bytes){
 if(i<0||i>=43||bytes!=(ty==39?13369344:9633792)||!(ty==39||ty==18))return -1;
 if(cpu==2){type[i]=ty;host[i]=cpu;blob[i]=bytes;return 0;}
 type[i]=ty;host[i]=cpu;blob[i]=bytes;
 if(cpu){CK(cudaMallocHost(&layers[i],bytes*256));}
 else {CK(cudaMalloc(&layers[i],bytes*256));}return 0;
}
API use_file(int i,U* p){
 layers[i]=p;
 return 0;
}
API put(int i,size_t offset,U *data,size_t sz){
 U *dst=(i<0?D:layers[i])+offset;
 if(i>=0&&host[i])memcpy(dst,data,sz);
 else {CK(cudaMemcpy(dst,data,sz,cudaMemcpyHostToDevice));}
 return 0;
}
API bind_offsets(int64_t *p){
 auto set=[&](void* dst,int n){for(int j=0;j<n;j++,p++){U *v=*p<0?nullptr:D+*p;memcpy((U*)dst+j*8,&v,8);}};
 set(&G,6);set(L,43*26);return 0;
}
#include "dynamic.cuh"
__global__ void embed(B *w,F *h){
 int i=blockIdx.x*256+threadIdx.x;
 h[i]=__uint_as_float(unsigned(w[i%4096])<<16);
}
__global__ void rope(F *x,int delta,int compressed,int inverse){int t=dpos+delta;
 int j=threadIdx.x;
 F mix=compressed?fminf(1,fmaxf(0,(j-15.f)/10.f)):0;
 F ph=t*powf(compressed?160000.f:10000.f,-j/32.f)*(1-mix*15/16)*inverse;
 F s,c;sincosf(ph,&s,&c);
 x+=blockIdx.x*512+448+j*2;
 F u=x[0],v=x[1];x[0]=u*c-v*s;x[1]=u*s+v*c;
}
__global__ void compress(F *a,F *s,F *out,int ratio,int unused){int t=dpos;
 int j=threadIdx.x+blockIdx.x*256;
 int n=ratio==4&&t>=7?8:ratio;
 F m=__int_as_float(0xff800000u);
 for(int k=0;k<n;k++){
  int pos=t-n+1+k;
  int at=ratio==4?(pos%8)*1024+(k<n-4?0:512):pos%128*512;
  m=fmaxf(m,s[at+j]);
 }
 F sum=0,den=0;
 for(int k=0;k<n;k++){
  int pos=t-n+1+k;
  int at=ratio==4?(pos%8)*1024+(k<n-4?0:512):pos%128*512;
  F w=expf(s[at+j]-m);sum+=w*a[at+j];den+=w;
 }
 out[j]=sum/den;
}
__global__ void add_bias(F *a,F *b){int j=threadIdx.x;a[j]+=b[j];}
__global__ void score(F *q,F *keys,F *sink,F *prob,int r){int n=count_keys(r);
 int h=blockIdx.x,l=threadIdx.x%32;
 __shared__ F row[8320],qq[512];
 qq[threadIdx.x]=q[h*512+threadIdx.x];qq[threadIdx.x+256]=q[h*512+threadIdx.x+256];__syncthreads();
 for(int k=threadIdx.x/32;k<n;k+=8){
  F v=0;for(int j=0;j<16;j++)v=__fmaf_rn(qq[l+32*j],keys[k*512+l+32*j],v);
  v=warp_sum(v);if(!l)row[k]=v*.04419417382415922f;
 }
 __syncthreads();
 if(threadIdx.x<32){
  F m=sink[h];for(int j=l;j<n;j+=32)m=fmaxf(m,row[j]);
  for(int j=16;j;j/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
  F z=0;for(int j=l;j<n;j+=32){row[j]=expf(row[j]-m);z+=row[j];}
  z=warp_sum(z)+expf(sink[h]-m);
  for(int j=l;j<n;j+=32)prob[h*8320+j]=row[j]/z;
 }
}
__global__ void aggregate(F *p,F *keys,F *out,int ratio){int n=count_keys(ratio);
 int h=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
 p+=h*8320;keys+=j;int k=0;float v=0;
 for(;k+15<n;k+=16){
  float f[16],u[16];
  #pragma unroll
  for(int m=0;m<16;m++){f[m]=keys[(k+m)*512];u[m]=p[k+m];}
  #pragma unroll
  for(int m=0;m<16;m++)v=__fmaf_rn(f[m],u[m],v);
 }
 #pragma unroll
 for(int m=0;m<16;m++)if(k+m<n)v=__fmaf_rn(p[k+m],keys[(k+m)*512],v);
 out[h*512+j]=v;
}
__global__ void hash_select(F *r,int *table,int *idx,F *w){table+=did*6;
 F sum=0;
 for(int j=0;j<6;j++){
  int id=table[j];idx[j]=id;F z=r[id];w[j]=sqrtf(fmaxf(z,0)+log1pf(expf(-fabsf(z))));sum+=w[j];
 }
 for(int j=0;j<6;j++)w[j]*=1.5f/sum;
}
__device__ F act(F g,F u){g=fminf(g,10);return g/(1+expf(-g))*fminf(fmaxf(u,-10),10);}
__global__ void shared_act(F *a,F *b){int i=blockIdx.x*256+threadIdx.x;a[i]=act(a[i],b[i]);}
#include "u_pool.cuh"
API d4_pack_abi(){return 2;}
#include "u_tiles.cuh"
#include "fp4w.cuh"
#include "rare.cuh"
__global__ void quant_digits(const F *input,block_q8_1 *dst,ActDigits *words){
 int j=blockIdx.x*blockDim.x+threadIdx.x,l=threadIdx.x&31;
 int q=(int)q8_1_store_code(input[j],dst,j);
 unsigned digit=0,source=(l&3)*8;
 #pragma unroll
 for(int k=0;k<8;k++){
  int z=__shfl_sync(0xffffffff,q,source+k);
  unsigned d=(abs(z)>>((l>>2)*2))&3;
  digit|=(d|(z<0?8u:0u))<<(4*k);
 }
 if(l<16)words[j/64].word[(j&32)/2+l]=digit;
}

static int tensor_layers=0;
API set_fp4(int n){tensor_layers=n;if(n)return prepare_digits();return 0;}
inline bool can_use(int i){return type[i]==39&&(tensor_layers>=5||(tensor_layers>=3&&i<3));}
API upload_mx(int i,int e,U*data){
 if(!can_use(i))return pool_put(i,e,data);
 auto& p=pool[i];if(p.tier[e]||p.size!=13369344)return -52;
 CK(cudaMemcpyAsync(stage,data,p.size,cudaMemcpyHostToDevice,st));
 reformat(p.a[e],stage);CK(cudaStreamSynchronize(st));return 0;
}

API upgrade_mx(int i,int e,U*data){
 if((unsigned)i>=43||(unsigned)e>=256||!pool[i].wide)return -86;
 U *dest=pool[i].a[e];
 if((uintptr_t)dest-(uintptr_t)pool[i].wide>=(size_t)pool[i].nx*13369344)return -87;
 CK(cudaMemcpyAsync(stage,data,13369344,cudaMemcpyHostToDevice,st));
 reformat(dest,stage);CK(cudaStreamSynchronize(st));return 0;
}
static __device__ float iqgain;
static __device__ float modulated[11008];
API modulate(float *data){CK(cudaMemcpyToSymbol(modulated,data,11008*4));return 0;}
__device__ inline float local_gain(const Expert &p,int k){
 float v=modulated[p.layer*256+k];return v>0?v:iqgain;
}
API scale_iq(float gain){
 CK(cudaMemcpyToSymbol(iqgain,&gain,4));return 0;
}
template<int T,bool Mixed=false,bool Batch=false>__global__ void gu(Expert p,int *ids,block_q8_1 *x,F *out,ActDigits *xd=nullptr){
 if constexpr(Batch){
  int t=blockIdx.z;ids+=t*6;x+=t*128;out+=t*12288;xd+=t*64;
 }
 if constexpr(Mixed)if(p.tag&&p.tag[ids[blockIdx.y]]==2){rare_body<true>(p,ids,x,out);return;}
 if constexpr(Mixed)if(!p.tag||p.tag[ids[blockIdx.y]]){
  if(blockIdx.x<128)tensor_body<true>(p,ids,xd,x,out);
  return;
 }
 constexpr size_t stride=T==39?2176:1568;
 int e=blockIdx.y,r=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;

 U *w=p.get(ids[e],e,6144*stride)+r*stride;
 F a=row_dot<T>(w,x,4096/Fmt<T>::qk,l),b=row_dot<T>(w+stride*2048,x,4096/Fmt<T>::qk,l);
 if(!l){float g=local_gain(p,ids[e]);out[e*2048+r]=act(a*g,b*g);}
}
template<int T,bool Mixed=false,bool Batch=false>__global__ void down(Expert p,int *ids,block_q8_1 *x,F *out,ActDigits *xd=nullptr){
 if constexpr(Batch){
  int t=blockIdx.z;ids+=t*6;x+=t*384;out+=t*24576;xd+=t*192;
 }
 if constexpr(Mixed)if(p.tag&&p.tag[ids[blockIdx.y]]==2){rare_body<false>(p,ids,x,out);return;}
 if constexpr(Mixed)if(!p.tag||p.tag[ids[blockIdx.y]]){
  if(blockIdx.x<256)tensor_body<false>(p,ids,xd,x,out);
  return;
 }
 constexpr size_t stride=T==39?1088:784;
 int e=blockIdx.y,r=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;

 U *w=p.get(ids[e],e,12288*stride)+(8192+r)*stride;
 F v=row_dot<T>(w,x+e*64,2048/Fmt<T>::qk,l);
 if(!l)out[e*4096+r]=v*local_gain(p,ids[e]);
}
__global__ void finish(F *y,F *r,F *weights){
 int j=blockIdx.x*256+threadIdx.x;F v=y[j];
 for(int k=0;k<6;k++)v+=weights[k]*r[k*4096+j];
 y[j]=v;
}
__global__ void head_mix(F *h,F *fn,F *s,F *b,F *out){
 int j=threadIdx.x;
 __shared__ F pre[4];
 if(j<128){
  int z=j/32;F p=0,r=0;
  for(int k=j%32;k<16384;k+=32){p+=h[k]*fn[z*16384+k];r+=h[k]*h[k];}
  p=warp_sum(p);r=warp_sum(r);
  if(j%32==0)pre[z]=1/(1+expf(-(p*rsqrtf(r/16384+1e-6f)*s[0]+b[z])))+1e-6f;
 }
 __syncthreads();
 for(int k=j;k<4096;k+=256){F v=0;for(int z=0;z<4;z++)v+=h[z*4096+k]*pre[z];out[k]=v;}
}

inline void mv(F *x,B *a,F *b,int k,int n){bf16_gemv_fp32_mmvf(x,a,b,k,n,st);}
inline void rms(F *x,F *w,F *y,int k,int n=1){rms_norm_rows(x,w,n,k,1e-6f,y,st);}
#include "compact.cuh"
#include "indexf.cuh"

static int* routes;
static F* routing;
static cudaEvent_t events[43][6];
static int profiling=0;
API configure(int mode){
 if(!routes){
  CK(cudaMalloc(&routes,43*6*4));CK(cudaMalloc(&routing,43*6*4));
  for(auto &r:events)for(auto &e:r)CK(cudaEventCreate(&e));
 }
 profiling=mode;return 0;
}
API capture(int *chosen,F *weights,F *ms){
 CK(cudaMemcpy(chosen,routes,43*6*4,cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(weights,routing,43*6*4,cudaMemcpyDeviceToHost));
 if(profiling)for(auto &r:events)for(int j=0;j<5;j++)CK(cudaEventElapsedTime(ms++,r[j],r[j+1]));
 return 0;
}
__global__ void trace6(int *ids,F *w,int *rd,F *rw){
  int j=threadIdx.x; rd[j]=ids[j];rw[j]=w[j];
}
#define MARK(k) if(profiling)CK(cudaEventRecord(events[i][k],st))
static int attention_step(int i,int t,F *x,F *q,F *a,F *b,F *tmp,F *slot,bool loaded){
  const auto& l=L[i];int ratio=i<2?0:(i%2?128:4);
  rope<<<64,32,0,st>>>(q,0,ratio,1);
  if(ratio==4&&index_step(i,t,x,a,tmp,b))return -12;
  F *keys=K+i*640*512;
  if(!loaded){v8<4096>(x,l.kv,tmp,512);rms(tmp,l.kn,slot,512);}
  rope<<<1,32,0,st>>>(slot,0,ratio,1);ring_store<<<1,512,0,st>>>(slot,keys);
  if(ratio){
   F *av=A+i*128*1024,*sc=S+i*128*1024;int width=ratio==4?1024:512;
   mv(x,l.ck,a,4096,width);mv(x,l.cg,b,4096,width);
   put_proj<<<1,width,0,st>>>(a,b,av,sc,l.ape,ratio);
   if((t+1)%ratio==0){
    F *comp=b;
    compress<<<2,256,0,st>>>(av,sc,tmp,ratio,t);rms(tmp,l.cn,comp,512);
    rope<<<1,32,0,st>>>(comp,1-ratio,ratio,1);
    put_row<<<1,512,0,st>>>(comp,memoryKV[i],ratio);
   }
  }
  if(ratio){
    bool indexed=ratio==4&&(t+1)/4>512;
    int bound=ratio==128?128+((t/2048)+1)*16:640;
    assemble<<<bound,256,0,st>>>(keys,memoryKV[i],indexed?order:nullptr,scratch,ratio);
    keys=scratch;
  }
  score<<<64,256,0,st>>>(q,keys,l.sink,probs,ratio);
  aggregate<<<dim3(8,64),64,0,st>>>(probs,keys,tmp,ratio);
  rope<<<64,32,0,st>>>(tmp,0,ratio,-1);
  return 0;
}
static int core_body(int t,int start=0,int end=43,const Pool *override_pool=nullptr){
 if(!override_pool)embed<<<64,256,0,st>>>(G.emb,H);
 HcArgs hc;hc.n_embd=4096;hc.rms_eps=1e-6f;
 RouterArgs ra;ra.n_expert=256;ra.n_embd=4096;ra.k=6;ra.weight_scale=1.5f;
 F *x=buf,*y=x+4096,*tmp=y+4096,*q=tmp+32768,*a=q+32768,*b=a+32768,*w=b+32768;
 for(int i=start;i<end;i++){
  const auto& l=L[i];
  MARK(0);
  hc_mixes(H,l.af,l.as,l.ab,1,hc,W,C,st);
  hc_pre(H,C,24,1,4096,y,st);
  rms(y,l.an,x,4096);
  v8<4096>(x,l.qa,tmp,1024);rms(tmp,l.qn,a,1024);v8<1024>(a,l.qb,tmp,32768);
  rms(tmp,ones,q,512,64);
  if(int err=attention_step(i,t,x,q,a,b,tmp,a,false))return err;
  compact_mv<4096,1024><<<8192,256,0,st>>>(tmp,(U*)l.oa,a,8192);
  v8<8192>(a,l.ob,y,4096);
  hc_post(y,H,C,24,1,4096,H,st);
  hc_mixes(H,l.ff,l.fs,l.fb,1,hc,W,C,st);hc_pre(H,C,24,1,4096,y,st);rms(y,l.fn,x,4096);
  if(i<3){
    mv(x,l.gate,tmp,4096,256);hash_select<<<1,1,0,st>>>(tmp,l.table,sel,w);
  }else router_bf16(x,l.gate,l.bias,1,ra,tmp,sel,w,st);
  if(profiling)trace6<<<1,6,0,st>>>(sel,w,routes+i*6,routing+i*6);MARK(1);
  const Pool& src=override_pool?*override_pool:pool[i];
  Expert p={src.lookup,src.gpuPin,stage,src.size*src.np};p.tag=src.tag;p.layer=i;
  bool overlap_ok=overlap&&src.mode&&service_thread&&!profiling;
  if(overlap_ok){CK(cudaEventRecord(split_event,st));CK(cudaStreamWaitEvent(fetch_st,split_event,0));}
  cudaStream_t fetch=overlap_ok?fetch_st:st;
  if(src.mode==2 && service_thread){
   p.device=extra[i].gpu;
   choose_missing<<<1,32,0,fetch>>>(src.lookup,sel,extra[i].base,extra[i].count,int(src.size),extra[i].gpu,zc_hits+i,gpuQ,i,gpuBounce);
  }else if(src.mode==2){
   CK(cudaMemcpyAsync(cpuids,sel,24,cudaMemcpyDeviceToHost,st));
   CK(cudaEventRecord(ready,st));
  }
  auto& poolx=extra[i];
  if(src.mode==3){
   p.device=poolx.gpu;
   choose_cold<true><<<1,32,0,fetch>>>(src.lookup,sel,src.gpu,src.size*src.ng,poolx.base,poolx.count,(int)src.size,poolx.gpu,zc_hits+i);
   fill_cold<<<dim3(128,6),256,0,fetch>>>(poolx.gpu,(int)src.size);
  }else if(src.mode==1&&poolx.count&&!(strategy&2)){
   p.device=poolx.gpu;
   choose_cold<false><<<1,32,0,fetch>>>(src.lookup,sel,src.gpuPin,p.cap,poolx.base,poolx.count,(int)src.size,poolx.gpu,zc_hits+i);
   fill_cold<<<dim3(128,6),256,0,fetch>>>(poolx.gpu,(int)src.size);
  }else if(src.mode==1){
   if(strategy&1)p.cap=0;
   else move_pinned<<<dim3(192,6),256,0,st>>>(src.lookup,sel,src.gpuPin,p.cap,stage,(int)src.size,zc_hits+i);
  }
  if(src.mode==2 && service_thread){
   tile_load<<<dim3(int(src.size)/(192*1024),6),256,0,fetch>>>(poolx.gpu,(int)src.size,gpuQ,src.tag,sel);
   await_transfer<<<1,1,0,fetch>>>(poolx.gpu,gpuQ);
  }
  if(overlap_ok)CK(cudaEventRecord(join_event,fetch));
  MARK(2);
  compact_mv<4096,0,true><<<4096,256,0,st>>>(x,(U*)l.sg,a,2048,(U*)l.su,b);shared_act<<<8,256,0,st>>>(a,b);v8<2048>(a,l.sd,y,4096);
  if(overlap_ok)CK(cudaStreamWaitEvent(st,join_event,0));
  if(src.mode==2&&!service_thread){
   if(nsave<6)return -137;
   CK(cudaEventSynchronize(ready));
   int z[6];bool use=poolx.count&&!(strategy&2);
   for(int e=0;e<6;e++){
    int k=cpuids[e];if((unsigned)k>=256)return -3;
    z[e]=src.tier[k]==2?-2:-1;
   }
   if(use)poolx.rec.choose(cpuids,z,poolx.count);
   for(int e=0;e<6;e++){
    int k=cpuids[e];if((unsigned)k>=256)return -3;
    if(use){
     if(z[e]<0){p.chosen[e]=src.a[k];continue;}
     p.chosen[e]=poolx.base+(z[e]&31)*src.size;
     if(z[e]<32)continue;
    }else if(src.tier[k]!=2)continue;
    U *data=src.file[k];size_t amount=src.size;
    if(src.alt[k]){data=src.alt[k];amount=7077888;}
    if(workers){
     U *tile=bouncebuf+e*src.size;
     bounce(tile,data,(int)amount,workers);
     data=tile;
    }
    CK(cudaMemcpyAsync(use?p.chosen[e]:stage+e*src.size,data,amount,cudaMemcpyHostToDevice,st));traffic[2]+=amount;
   }
  }
  MARK(3);
  if(p.tag||can_use(i)){
   quant_digits<<<16,256,0,st>>>(x,qin,dig);
   gu<18,true><<<dim3(p.tag?256:128,6),256,0,st>>>(p,sel,qin,a,dig);
   quant_digits<<<48,256,0,st>>>(a,qmid,dig);
   down<18,true><<<dim3(p.tag?512:256,6),256,0,st>>>(p,sel,qmid,b,dig);
  }else{
  quantize_q8_1_kernel<false><<<16,256,0,st>>>(x,qin,4096);
  if(type[i]==39)gu<39><<<dim3(256,6),256,0,st>>>(p,sel,qin,a);
  else gu<18><<<dim3(256,6),256,0,st>>>(p,sel,qin,a);
  quantize_q8_1_kernel<false><<<48,256,0,st>>>(a,qmid,12288);
  if(type[i]==39)down<39><<<dim3(512,6),256,0,st>>>(p,sel,qmid,b);
  else down<18><<<dim3(512,6),256,0,st>>>(p,sel,qmid,b);
  }
  MARK(4);
  finish<<<16,256,0,st>>>(y,b,w);hc_post(y,H,C,24,1,4096,H,st);
  MARK(5);
 }
 return 0;
}
static cudaGraphExec_t graphs[3]={};
static int live_bucket=-1;
static int with_graph=1;
API graph_mode(int v){with_graph=v;return 0;}
#include "top.cuh"
static int decode(int id,int t,F* output,bool greedy=false){
 if(id<0||id>=129280||t<0||t>=context||!embedding_source)return -2;
 F *x=buf,*y=x+4096;
 CK(cudaMemcpyAsync(G.emb,embedding_source+8192*id,8192,cudaMemcpyHostToDevice,st));
 set_step<<<1,1,0,st>>>(t,id);
 if(with_graph&&service_thread&&!profiling){
  int phase=(t%128==127)?2:(t%4==3)?1:0;
  int bucket=(t/2048)*2+((t+1)/4>512);
  if(live_bucket!=bucket){
   for(auto &h:graphs)if(h){CK(cudaGraphExecDestroy(h));h=nullptr;}
   live_bucket=bucket;
  }
  if(!graphs[phase]){
   cudaGraph_t graph=nullptr;
   CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeRelaxed));
   int err=core_body(t);
   CK(cudaStreamEndCapture(st,&graph));
   if(err)return err;
   CK(cudaGraphInstantiate(&graphs[phase],graph,0));
   CK(cudaGraphDestroy(graph));
  }
  CK(cudaGraphLaunch(graphs[phase],st));
 }else if(int err=core_body(t))return err;
 if(output||greedy){
  head_mix<<<1,256,0,st>>>(H,G.hf,G.hs,G.hb,x);rms(x,G.norm,y,4096);mv(y,G.out,Z,4096,129280);
  if(greedy){
   choose_best<false><<<505,256,0,st>>>(Z,maxima,selected);
   choose_best<true><<<1,256,0,st>>>(Z,maxima,selected);
   CK(cudaMemcpyAsync(selected_host,selected,4,cudaMemcpyDeviceToHost,st));
  }else CK(cudaMemcpyAsync(output,Z,129280*4,cudaMemcpyDeviceToHost,st));
 }
 CK(cudaGetLastError());CK(cudaStreamSynchronize(st));return 0;
}
API step(int id,int t,F *output){
 try{ActiveStep active;int ret=decode(id,t,output);if(service_thread&&hostQ->abort)return -40-hostQ->abort;return ret;}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -4;}
}


API next_id(int id,int t){
 try{
  ActiveStep active;int ret=decode(id,t,nullptr,true);
  if(ret)return ret>0?-1000-ret:ret;
  if(service_thread&&hostQ->abort)return -40-hostQ->abort;
  return *selected_host;
 }catch(const std::exception& e){fprintf(stderr,"%s\\n",e.what());return -4;}
}

#include <vector>
#include "r_seq.cuh"

#include "prefix.cuh"
