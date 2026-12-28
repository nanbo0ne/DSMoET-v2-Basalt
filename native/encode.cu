#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"
using U=unsigned char;
__device__ __constant__ float mag[8]={0,.5f,1,1.5f,2,3,4,6};
__device__ float value(int g,int j){return (iq3xxs_grid[g]>>(j*8))&255;}
__global__ void lookup(U *tab){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float a=(1+(i>>12))/2048.f,best=1e10f;int idx=0;
 for(int g=0;g<256;g++){
   float err=0;
   #pragma unroll
   for(int j=0;j<4;j++){float diff=mag[(i>>(3*j))&7]-value(g,j)*a;err+=diff*diff;}
   if(err<best){idx=g;best=err;}
 }
 tab[i]=idx;
}
__global__ void encode(const U *in,U *out,const U *tab,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x, l=i%8;
 if(i>=n)return;
 in+=i*17;out+=i/8*98;
 float unit=__uint_as_float((unsigned)in[0]<<23),v[32],sum=0,mx=0;
 unsigned signs=0;int key[8]={};
 #pragma unroll
 for(int k=0;k<4;k++){
   unsigned bits=0;float low=100;int least=0;
   #pragma unroll
   for(int j=0;j<8;j++){
     int z=k*8+j,u=(in[1+z%16]>>(4*(z/16)))&15;
     bits|=(u>>3)<<j;
     float t=mag[u&7];sum+=t*t;mx=fmaxf(t,mx);
     v[z]=t;if(t<low){least=j;low=t;}
   }
   if(__popc(bits)&1){bits^=1<<least;v[k*8+least]=-low;}
   signs|=(bits&127)<<(k*7);
 }
 #pragma unroll
 for(int z=0;z<32;z++){
  int u=(in[1+z%16]>>(4*(z/16)))&7;
  key[z/4]|=(v[z]<0?0:u)<<(3*(z%4));
 }
 float a=fmaxf(mx/60.f,sqrtf(sum/32)/22.f)*unit;
 for(int j=4;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j,8));
 float d=__half2float(__float2half(a/7.75f));
 if(!l)*reinterpret_cast<half*>(out)=__float2half(d);
 float best=1e30f;
 unsigned b=0;int last=0;
 for(int s=0;s<16;s++){
   float scale=(s+.5f)*.5f*d/fmaxf(unit,1e-30f);
   if(s>0 && scale>mx/14.f)break;
   int h=max(0,min(511,__float2int_rn(scale*2048.f)-1));
   float e=0;
   #pragma unroll
   for(int k=0;k<8;k++){
     int g=tab[(h<<12)+key[k]];
     #pragma unroll
     for(int j=0;j<4;j++){float x=v[k*4+j]-scale*value(g,j);e+=x*x;}
   }
   if(e<best){best=e;b=s;last=h;}
 }
 #pragma unroll
 for(int k=0;k<8;k++)out[2+8*l+k]=tab[(last<<12)+key[k]];
 signs|=b<<28;
 for(int j=0;j<4;j++)out[66+l*4+j]=signs>>(8*j);
}
#define CUDA(a) do{auto r=(a);if(r!=cudaSuccess)return (int)r;}while(0)
extern "C" __declspec(dllexport) int quant(const U *src,U *dst,int n){
 static U *a,*b,*tab;
 if(n<=0||n%128||n>4194304)return -1;
 if(!tab){
  CUDA(cudaMalloc(&a,4194304*17));CUDA(cudaMalloc(&b,4194304*98/8));CUDA(cudaMalloc(&tab,1<<21));
  lookup<<<16384,128>>>(tab);CUDA(cudaGetLastError());
 }
 CUDA(cudaMemcpy(a,src,n*17,cudaMemcpyHostToDevice));
 encode<<<n/128,128>>>(a,b,tab,n);CUDA(cudaGetLastError());
 CUDA(cudaMemcpy(dst,b,n/8*98,cudaMemcpyDeviceToHost));return 0;
}
