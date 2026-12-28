// W2.25 is built once for the frozen low-frequency set. 32 values + one code byte per block.
struct Word2{unsigned v;float s;};
static __device__ Word2 words2[256];
static __device__ float threshold2[256];
static __device__ U index2[32768];
static __device__ float factor2;
static __device__ __constant__ float e2m1m[8]={0,.5f,1,1.5f,2,3,4,6};
API config2(U *lut,unsigned *q,float *s,float *lim){
 Word2 words[256];for(int i=0;i<256;i++)words[i]={q[i],s[i]};
 CK(cudaMemcpyToSymbol(words2,words,sizeof(words)));
 CK(cudaMemcpyToSymbol(index2,lut,32768));CK(cudaMemcpyToSymbol(threshold2,lim,1024));
 return 0;
}
API gain2(float f){CK(cudaMemcpyToSymbol(factor2,&f,4));return 0;}
__global__ void bits2(const U* in,U* out){
 int lane=threadIdx.x&31;
 int group=(blockIdx.x*256+threadIdx.x)/32;
 const U* src=in+group*17;
 int v=(src[1+(lane&15)]>>(lane>=16?4:0))&15;
 float x=e2m1m[v&7],total=warp_sum(x),best=-1,lo=0,hi=0;
 // Enumerating the seven distinct partitions of the E2M1 magnitudes
 // gives the symmetric two-center SSE minimum for each group.
 #pragma unroll
 for(int j=0;j<7;j++){
  bool left=(v&7)<=j;
  float s=warp_sum(left?x:0),n=(float)__popc(__ballot_sync(0xffffffff,left));
  float l=s/fmaxf(n,1.f),h=(total-s)/fmaxf(32-n,1.f);
  float score=l*s+h*(total-s);
  if(score>best){lo=l;hi=h;best=score;}
 }
 int pos=min(7,max(0,int(src[0])-117))*4096+min(63,__float2int_rn(lo*16))*64+min(63,__float2int_rn(hi*8));
 U code=index2[pos];
 int z=((v&8)>>2)+int((x*__int_as_float(int(src[0])<<23))>threshold2[code]);
 unsigned a=(unsigned)z<<((lane&15)*2);
 #pragma unroll
 for(int k=8;k;k/=2)a|=__shfl_xor_sync(0xffffffff,a,k);
 if(!(lane&15))((unsigned*)out)[group*2+lane/16]=a;
 if(!lane)out[2097152+group]=code;
}
template<int K>__device__ __forceinline__ float dot2(const U *p,int row,const block_q8_1 *x){
 int lane=threadIdx.x&31;float s=0;
 int l=row*(K/32)+lane;
 #pragma unroll
 for(int j=0;j<K/32;j+=32){
  uint2 w=((const uint2*)p)[l+j];
  Word2 code=words2[p[2097152+l+j]];
  const block_q8_1* q=x+lane+j;
  int accum=0;
  #pragma unroll
  for(int k=0;k<4;k++){
   unsigned v=(k<2?w.x:w.y)>>((k&1)*16);
   unsigned e=__byte_perm(code.v,code.v,v&0x3333);
   unsigned d=__byte_perm(code.v,code.v,(v>>2)&0x3333);
   accum=__dp4a((int)__byte_perm(e,d,0x5140),((int*)q->qs)[2*k],accum);
   accum=__dp4a((int)__byte_perm(e,d,0x7362),((int*)q->qs)[2*k+1],accum);
  }
  s+=code.s*__low2float(q->ds)*accum;
 }
 return warp_sum(s)*factor2;
}

static __device__ unsigned long long n_rare;
API get_rare(unsigned long long *v){
 CK(cudaMemcpyFromSymbol(v,n_rare,8));unsigned long long z=0;CK(cudaMemcpyToSymbol(n_rare,&z,8));return 0;
}
// Offline packing only. Same bits2 kernel and input order as the runtime experiment.
API encode_rare(const U *source,U *host){
 if(!source||!host)return -112;
 static U *tmp=nullptr;
 if(!tmp){CK(cudaMalloc(&tmp,13369344+7077888));}
 CK(cudaMemcpy(tmp,source,13369344,cudaMemcpyHostToDevice));
 for(int j=0;j<3;j++)bits2<<<32768,256>>>(tmp+4456448*j,tmp+13369344+2359296*j);
 CK(cudaGetLastError());
 CK(cudaMemcpy(host,tmp+13369344,7077888,cudaMemcpyDeviceToHost));
 return 0;
}
template<bool Gu>__device__ __forceinline__ void rare_body(Expert p0,int* ids,const block_q8_1 *q,float *out){
 int e=blockIdx.y,r=blockIdx.x*8+threadIdx.x/32;
 U *p=p0.get(ids[e],e,9633792);
 constexpr int m=2359296;
 float z;
 if constexpr(Gu){
  if(!blockIdx.x&&!threadIdx.x)atomicAdd(&n_rare,1ull);
  z=act(dot2<4096>(p,r,q),dot2<4096>(p+m,r,q));
 }else z=dot2<2048>(p+m*2,r,q+e*64);
 if(!(threadIdx.x&31))out[e*(Gu?2048:4096)+r]=z;
}
