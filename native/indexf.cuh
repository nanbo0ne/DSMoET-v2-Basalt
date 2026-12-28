// First-generation Flash: 64 heads, separate overlapped 4:1 compressor and top-512 selection.
#include <cub/device/device_radix_sort.cuh>
#include <cuda_fp4.h>
struct IndexW {B *query,*weight,*kv,*gate; F *ape,*norm;};
static IndexW iw[43];
static half *memoryKV[43],*memoryI[43];
static F *ikv,*isc,*rank1,*rank2,*scratch;
static int *mapping,*order;
static void *space;
static size_t spacebytes;
static int context;
__global__ void identity(int* x,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)x[i]=i;}
API index_init(int ctx,int64_t *p){
 if(ctx<2048||ctx>1048576||ctx%128)return -9;context=ctx;
 for(int i=2;i<43;i++){
  int n=ctx/(i%2?128:4);
  CK(cudaMalloc(&memoryKV[i],size_t(n)*512*2));
  if(i%2)continue;
  CK(cudaMalloc(&memoryI[i],size_t(n)*128*2));
  for(int k=0;k<6;k++){U *v=D+*p++;memcpy((U*)&iw[i]+k*8,&v,8);}
 }
 CK(cudaMalloc(&ikv,43*2048*4));CK(cudaMalloc(&isc,43*2048*4));
 CK(cudaMalloc(&rank1,ctx));CK(cudaMalloc(&rank2,ctx));CK(cudaMalloc(&mapping,ctx));CK(cudaMalloc(&order,ctx));
 CK(cudaMalloc(&scratch,8320*512*4));
 identity<<<(ctx/4+255)/256,256,0,st>>>(mapping,ctx/4);
 CK(cub::DeviceRadixSort::SortPairsDescending(nullptr,spacebytes,rank1,rank2,mapping,order,ctx/4,0,32,st));
 CK(cudaMalloc(&space,spacebytes));
 return 0;
}
__global__ void store_row(F *x,half *y){y[threadIdx.x]=__float2half(x[threadIdx.x]);}
__global__ void restore_rows(half *x,int *idx,F *y){
 int row=blockIdx.x;int src=idx?idx[row]:row;
 y[row*512+threadIdx.x]=__half2float(x[src*512+threadIdx.x]);
}
__global__ void idx_mix(F *x,F *s,F *out,int unused){int t=dpos;
 int j=threadIdx.x;F m=__int_as_float(0xff800000u);
 for(int k=0;k<(t>=7?8:4);k++){int u=(t-k)%8*256+(k>=4?0:128)+j;m=fmaxf(m,s[u]);}
 F sum=0,w=0;
 for(int k=0;k<(t>=7?8:4);k++){int u=(t-k)%8*256+(k>=4?0:128)+j;F a=expf(s[u]-m);sum+=a*x[u];w+=a;}
 out[j]=sum/w;
}
__global__ void idx_rotate(F *x,int delta){int pos=dpos+delta;
 int j=threadIdx.x;
 x+=blockIdx.x*128;
 __shared__ F a[128];
 F v=x[j];
 if(j>=64){
   int k=(j-64)/2;
   F mix=fminf(1,fmaxf(0,(k-15.f)/10.f)),si,co;
   sincosf(pos*powf(160000.f,-k/32.f)*(1-mix*15/16),&si,&co);
   v=v*co+((j&1)?si:-si)*x[j^1];
 }
 for(int d=1;d<128;d*=2){a[j]=v;__syncthreads();v=(j&d)?a[j^d]-v:v+a[j^d];__syncthreads();}
 v*=.088388347648f;
 F high=fabsf(v);
 for(int k=16;k;k/=2)high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,k));
 F unit=exp2f(ceilf(log2f(fmaxf(1e-28f,high)/6)));
 x[j]=float(__nv_fp4_e2m1(v/unit))*unit;
}
__global__ void idx_score(F *query,F *weight,half *keys,F *r){
 __shared__ F v[128],total[8];
 int i=blockIdx.x,j=threadIdx.x,w=j/32,k=j%32;
 if(i>=(dpos+1)/4){if(!j)r[i]=__int_as_float(0xff800000);return;}
 if(j<128)v[j]=__half2float(keys[i*128+j]);
 __syncthreads();
 F val=0;
 for(int h=w;h<64;h+=8){
   F z=0;
   #pragma unroll
   for(int u=k;u<128;u+=32)z+=v[u]*query[h*128+u];
   z=warp_sum(z);val+=fmaxf(0,z)*weight[h];
 }
 if(!k)total[w]=val;__syncthreads();
 if(!j){F acc=0;for(int z=0;z<8;z++)acc+=total[z];r[i]=acc;}
}
#include "index_mma.cuh"
static int index_step(int i,int t,F *x,F *qr,F *temp,F *work){
 int n=(t+1)/4;auto l=iw[i];
 F *av=ikv+i*2048,*sc=isc+i*2048;
 mv(x,l.kv,temp,4096,256);mv(x,l.gate,work,4096,256);
 put_proj<<<1,256,0,st>>>(temp,work,av,sc,l.ape,4);
 if(t%4==3){
  idx_mix<<<1,128,0,st>>>(av,sc,temp,t);rms(temp,l.norm,work,128);
  idx_rotate<<<1,128,0,st>>>(work,-3);put_row<<<1,128,0,st>>>(work,memoryI[i],4);
 }
 if(n>512){n=std::min(context/4,((t/2048)+1)*512);
  v8<1024>(qr,l.query,temp,8192);idx_rotate<<<64,128,0,st>>>(temp,0);
  mv(x,l.weight,work,4096,64);
  rank_mma<<<n/16,256,0,st>>>(temp,work,memoryI[i],rank1,n);
  size_t want=spacebytes;
  CK(cub::DeviceRadixSort::SortPairsDescending(space,want,rank1,rank2,mapping,order,n,0,32,st));
 }
 return 0;
}
