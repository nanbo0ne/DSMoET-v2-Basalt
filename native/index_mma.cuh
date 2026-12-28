// The indexer already rounds to block-scaled E2M1. Tensor cores evaluate
// 16 keys x 8 heads together. Keep the head weighting and final sum order.
__global__ void rank_mma(const F *q,const F *weight,const half *keys,F *out,int bound){
 int lane=threadIdx.x&31,w=threadIdx.x>>5,g=lane>>2,s=lane&3;
 int base=blockIdx.x*16,n=(dpos+1)/4;
 if(base>=n){if(threadIdx.x<16 && base+threadIdx.x<bound)out[base+threadIdx.x]=__int_as_float(0xff800000);return;}
 __shared__ F part[8][16];
 float d0=0,d1=0,d2=0,d3=0;
 #pragma unroll
 for(int j=0;j<128;j+=16){
   int k=j+s*2;
   const unsigned *a=(const unsigned*)(keys+(base+g)*128+k);
   unsigned a0=a[0],a1=a[512],a2=a[4],a3=a[516];
   const F *b=q+(8*g+w)*128+k;
   half2 lo=__floats2half2_rn(b[0],b[1]),hi=__floats2half2_rn(b[8],b[9]);
   asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
      :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<unsigned*>(&lo)),"r"(*reinterpret_cast<unsigned*>(&hi)));
 }
 F v[4]={d0,d1,d2,d3};
 #pragma unroll
 for(int h=0;h<2;h++){
  F z=0;
  #pragma unroll
  for(int j=0;j<8;j++){
   F a=__shfl_sync(0xffffffff,v[h*2+(j&1)],4*g+j/2);
   z+=fmaxf(0,a)*weight[8*j+w];
  }
  if(!s)part[w][g+8*h]=z;
 }
 __syncthreads();
 if(threadIdx.x<16 && base+lane<bound){
   F r=0;
   #pragma unroll
   for(int j=0;j<8;j++)r+=part[j][lane];
   out[base+lane]=base+lane<n?r:__int_as_float(0xff800000);
 }
}
