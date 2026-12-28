// Build-time only. Reblock projections with the very same round-trip
// check formerly performed at every load. No blanket quantization of BF16.
__global__ void compact_e4(const B* src,U *dst,int n,int *failure){
 const int i=blockIdx.x*256+threadIdx.x;
 unsigned v=((const unsigned*)src)[i];
 float a=__uint_as_float(v<<16),b=__uint_as_float(v&0xffff0000u);
 float m=fmaxf(fabsf(a),fabsf(b));
 #pragma unroll
 for(int k=16;k;k>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,k));
 // A warp covers 64 weights, always within a common 128x128 source block.
 int e=m>0?int((__float_as_uint(m)>>23))-127-8:0;
 if(m>448.f*__int_as_float((e+127)<<23))e++;
 float s=__int_as_float((e+127)<<23),inv=__int_as_float((127-e)<<23);
 auto z=__nv_cvt_float2_to_fp8x2(make_float2(a*inv,b*inv),__NV_SATFINITE,__NV_E4M3);
 __half2 h=__nv_cvt_fp8x2_to_halfraw2(z,__NV_E4M3);
 float2 y=__half22float2(h);
 if(__float_as_uint(y.x*s)!=__float_as_uint(a)||__float_as_uint(y.y*s)!=__float_as_uint(b))atomicAdd(failure,1);
 reinterpret_cast<unsigned short*>(dst)[i]=z;
 if(!(threadIdx.x&31))dst[n+(i>>5)]=U(e+127);
}
API encode_e4(const U*src,U*dst,int n){
 if(!src||!dst||n<=0||n%512||n>33554432)return -25;
 static B *tmp_dense=nullptr;
 static U *compact=nullptr;
 static int *bad_fp8=nullptr;
 if(!tmp_dense){CK(cudaMalloc(&tmp_dense,67108864));}
 if(!compact){CK(cudaMalloc(&compact,33554432+524288));}
 if(!bad_fp8){CK(cudaMalloc(&bad_fp8,4));}
 CK(cudaMemset(bad_fp8,0,4));
 CK(cudaMemcpy(tmp_dense,src,n*2,cudaMemcpyHostToDevice));
 compact_e4<<<n/512,256>>>(tmp_dense,compact,n,bad_fp8);
 CK(cudaGetLastError());
 int errors=0;
 CK(cudaMemcpy(&errors,bad_fp8,4,cudaMemcpyDeviceToHost));
 if(errors){fprintf(stderr,"%d failed FP8 roundtrips\n",errors);return -24;}
 CK(cudaMemcpy(dst,compact,n+n/64,cudaMemcpyDeviceToHost));
 return 0;
}
template<int N,int GROUP=0,bool DUAL=false>
__global__ void compact_mv(const float* __restrict__ x,const U* __restrict__ w,F *out,int rows,const U *v=nullptr,F *out2=nullptr){
 int row=blockIdx.x;
 if constexpr(DUAL)if(row>=rows){row-=rows;w=v;out=out2;}
 if constexpr(GROUP)x+=N*(row/GROUP);
 int lane=threadIdx.x&31;
 const unsigned short *r=(const unsigned short*)(w+row*N);
 const U *s=w+N*rows+(row*N>>6);
 float accum=0;
 #pragma unroll
 for(int j=0;j<N/512;j++){
  int k=threadIdx.x+256*j;
  float sc=__int_as_float(int(s[k/32])<<23);
  const float2 a=((const float2*)x)[k];
  __half2 h=__nv_cvt_fp8x2_to_halfraw2(r[k],__NV_E4M3);
  float2 f=__half22float2(h);
  accum=__fmaf_rn(f.x*sc,a.x,accum);
  accum=__fmaf_rn(f.y*sc,a.y,accum);
 }
 accum=warp_sum(accum);
 __shared__ float partial[8];
 if(lane==0)partial[threadIdx.x>>5]=accum;
 __syncthreads();
 if(threadIdx.x<32){
  float y=threadIdx.x<8?partial[threadIdx.x]:0.f;
  y=warp_sum(y);
  if(lane==0)out[row]=y;
 }
}
template<int K>inline void v8(F *x,B *w,F *out,int rows){compact_mv<K><<<rows,256,0,st>>>(x,(U*)w,out,rows);}

