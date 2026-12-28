// SM120 block-scaled FP4 tensor operations. The four columns per group
// store base-4 digits of the original q8 activation. FP4 inputs to MMA are
// lossless here. Products are exact integers, the original E8M0 and Q8
// scales are applied after each 16-value partial dot to keep Basalt's order.
#include <cuda_fp4.h>
struct FPFrag{uint4 a[32]; unsigned short scale[16];};
static_assert(sizeof(FPFrag)==544);
__device__ __forceinline__ unsigned mx8(const U *p,int t){
 unsigned x=unsigned(p[t*8&15])|(unsigned(p[(t*8&15)+1])<<8)|(unsigned(p[(t*8&15)+2])<<16)|(unsigned(p[(t*8&15)+3])<<24);
 p+=4;
 unsigned y=unsigned(p[t*8&15])|(unsigned(p[(t*8&15)+1])<<8)|(unsigned(p[(t*8&15)+2])<<16)|(unsigned(p[(t*8&15)+3])<<24);
 x=(x>>(t>=2?4:0))&0x0f0f0f0f;
 y=(y>>(t>=2?4:0))&0x0f0f0f0f;
 x=(x|(x>>4))&0x00ff00ff; y=(y|(y>>4))&0x00ff00ff;
 return __byte_perm(x,y,0x6420);
}
template<int K>
__global__ void tile_weight(FPFrag *dst,const U *src){
 const int n=threadIdx.x+blockIdx.x*blockDim.x;
 int lane=n%32,tile=n/32;
 int r0=tile/(K/64)*16+lane/4;
 int b=tile%(K/64);
 const U* lo=src+(r0*(K/32)+2*b)*17;
 const U* hi=lo+8*(K/32)*17;
 int t=lane%4;
 dst[tile].a[lane]=make_uint4(mx8(lo+1,t),mx8(hi+1,t),mx8(lo+18,t),mx8(hi+18,t));
 if(t<2){
  const U* p=t?hi:lo;
  dst[tile].scale[lane/4+t*8]=(unsigned short)(p[0]|(unsigned(p[17])<<8));
 }
}
inline void reformat(U *d,const U *x){
 constexpr int unit=4456448;
 tile_weight<4096><<<1024,256,0,st>>>((FPFrag*)d,x);
 tile_weight<4096><<<1024,256,0,st>>>((FPFrag*)(d+unit),x+unit);
 tile_weight<2048><<<1024,256,0,st>>>((FPFrag*)(d+2*unit),x+2*unit);
}
struct ActDigits {unsigned word[32];};
static ActDigits *dig;
API prepare_digits(){
 CK(cudaMalloc(&dig,192*sizeof(ActDigits)));return 0;
}
__global__ void split_digits(ActDigits *dst,const block_q8_1 *src){
 int n=threadIdx.x+blockIdx.x*blockDim.x;
 int lane=n%32;int g=lane/4;int tile=n/32;
 const int8_t *q=src[2*tile+(g>>2)].qs+(lane%4)*8;
 unsigned result=0;
 #pragma unroll
 for(int j=0;j<8;j++){
  int x=q[j];unsigned nib=(abs(x)>>((g&3)*2))&3;
  result|=(nib|(x<0?8u:0u))<<(4*j);
 }
 dst[tile].word[lane]=result;
}
// The PTX primitive and selector layout follow Basalt src/prefill/moe_fp4_common.cuh.
__device__ __forceinline__ void mma_4digit(float* c,uint4 a,unsigned b0,unsigned b1,unsigned sfb){
 const unsigned short z=0;
 const unsigned sfa=0x38383838;
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"r"(sfa),"h"(z),"h"(z),"r"(sfb),"h"(z),"h"(z));
}
__device__ __forceinline__ float select_digit(float x,float y,int t){
 float alt=__shfl_xor_sync(0xffffffff,t?x:y,1);
 return (t?y:x)+alt;
}
template<int K> __device__ __forceinline__ void dot16(const FPFrag *w,const ActDigits *x,const block_q8_1 *q,float *buf){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,t=lane&3;
 float p0=0,p1=0;
 unsigned sfb=(0x48u+((r&3)<<4))*0x01010101u;
 #pragma unroll 2
 for(int j=warp;j<K/64;j+=8){
  uint4 a=w[j].a[lane];unsigned b=x[j].word[lane];
  int s0=w[j].scale[r],s1=w[j].scale[r+8];
  float qd=__low2float(q[2*j+(t>>1)].ds);
  float l[4]={},h[4]={};
  const uint4 zero=make_uint4(0,0,0,0);
  mma_4digit(l,(t&1)?zero:a,r<4?b:0,r<4?0:b,sfb);
  mma_4digit(h,(t&1)?a:zero,r<4?b:0,r<4?0:b,sfb);
  float a0=select_digit(l[0]+l[1],h[0]+h[1],t&1);
  float a1=select_digit(l[2]+l[3],h[2]+h[3],t&1);
  float scale0=mxfp4_scale((s0>>((t>>1)*8))&255)*qd;
  float scale1=mxfp4_scale((s1>>((t>>1)*8))&255)*qd;
  p0+=a0*scale0;p1+=a1*scale1;
 }
 buf[r*32+warp*4+t]=p0;buf[(8+r)*32+warp*4+t]=p1;
}
static __device__ unsigned long long n_mx;
API get_mx(unsigned long long *v){
 CK(cudaMemcpyFromSymbol(v,n_mx,8));unsigned long long z=0;CK(cudaMemcpyToSymbol(n_mx,&z,8));return 0;
}
template<bool Gu> __device__ __forceinline__ void tensor_body(Expert p,int *ids,const ActDigits *xd,const block_q8_1 *q,float *out){
 constexpr int K=Gu?4096:2048;
 constexpr int unit=4456448;
 int e=blockIdx.y,warp=threadIdx.x/32,lane=threadIdx.x%32;
 if(p.tag&&!p.tag[ids[e]])return;
 if constexpr(Gu)if(!blockIdx.x&&!threadIdx.x)atomicAdd(&n_mx,1ull);
 U *w=p.get(ids[e],e,3*unit)+(Gu?0:2*unit);
 const FPFrag *r=(const FPFrag*)w+(K/64)*blockIdx.x;
 const ActDigits *d=xd+(Gu?0:32*e);q+=Gu?0:64*e;
 __shared__ float partial[Gu?1024:512];
 dot16<K>(r,d,q,partial);
 if constexpr(Gu)dot16<K>(r+8192,d,q,partial+512);
 __syncthreads();
 #pragma unroll
 for(int row=warp;row<16;row+=8){
  float z=warp_sum(partial[row*32+lane]);
  if constexpr(Gu)z=act(z,warp_sum(partial[512+row*32+lane]));
  if(!lane)out[e*(Gu?2048:4096)+blockIdx.x*16+row]=z;
 }
}
