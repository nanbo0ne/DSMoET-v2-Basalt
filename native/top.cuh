struct Best{float value;int id;};
static Best* maxima;
static int *selected,*selected_host;
__device__ __forceinline__ Best better(Best a,Best b){
 return (b.value>a.value||(b.value==a.value&&b.id<a.id))?b:a;
}
__device__ __forceinline__ Best warp_max(Best a){
 #pragma unroll
 for(int k=16;k;k>>=1){
  Best b={__shfl_xor_sync(0xffffffff,a.value,k),__shfl_xor_sync(0xffffffff,a.id,k)};
  a=better(a,b);
 }
 return a;
}
template<bool Final>
__global__ void choose_best(const float* scores,Best *parts,int *next){
 int t=threadIdx.x,k=blockIdx.x*256+t;
 Best z={-3.402823466e+38f,2147483647};
 __shared__ Best buf[8];
 if constexpr(Final){
  z=parts[t];if(t+256<505)z=better(z,parts[t+256]);
 }else{
  float v=scores[k];
  z=isfinite(v)?Best{v,k}:Best{__int_as_float(0x7f800000),-1};
 }
 z=warp_max(z);
 if((t&31)==0)buf[t>>5]=z;
 __syncthreads();
 if(t<32){
  z=warp_max(buf[t&7]);
  if(!t){if constexpr(Final)*next=z.id;else parts[blockIdx.x]=z;}
 }
}
API init_choice(){
 CK(cudaMalloc(&maxima,505*sizeof(Best)));CK(cudaMalloc(&selected,4));CK(cudaMallocHost(&selected_host,4));return 0;
}

