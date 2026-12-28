// Reuse each FP8 weight across eight positions. Same FP32 FMAs and
// reduction tree as compact_mv. No activation requantization.
template<int N,int GROUP=0>
__global__ void prompt_mv(const F *x,const U *w,F *out,int rows,int n){
 int row=blockIdx.x,t=blockIdx.y*8,j=threadIdx.x;
 constexpr int stride=GROUP?N*8:N;
 if constexpr(GROUP)x+=N*(row/GROUP);
 const unsigned short *r=(const unsigned short*)(w+row*N);
 const U *s=w+N*rows+(row*N>>6);
 float acc[8]={};
 #pragma unroll 2
 for(int a=0;a<N/512;a++){
   int k=j+256*a;
   float scale=__int_as_float(int(s[k/32])<<23);
   __half2 z=__nv_cvt_fp8x2_to_halfraw2(r[k],__NV_E4M3);
   float2 v=__half22float2(z);
   v.x*=scale;v.y*=scale;
   #pragma unroll
   for(int b=0;b<8;b++){
    float2 u=((const float2*)(x+min(t+b,n-1)*stride))[k];
    acc[b]=__fmaf_rn(v.x,u.x,acc[b]);
    acc[b]=__fmaf_rn(v.y,u.y,acc[b]);
   }
 }
 __shared__ F partial[8][8];
 #pragma unroll
 for(int b=0;b<8;b++){
   float sum=warp_sum(acc[b]);
   if(!(j&31))partial[b][j>>5]=sum;
 }
 __syncthreads();
 int b=j>>5,lane=j&31;
 float y=warp_sum(lane<8?partial[b][lane]:0.f);
 if(!lane&&t+b<n)out[(t+b)*rows+row]=y;
}
template<int N,int G=0>static void pmv(F *x,B *w,F *out,int rows,int n){
 prompt_mv<N,G><<<dim3(rows,(n+7)/8),256,0,st>>>(x,(U*)w,out,rows,n);
}
constexpr int PT=16;
struct PromptWork{
 F c[PT*24],work[PT*4096],x[PT*4096],y[PT*4096],qa[PT*1024],kv[PT*512],
   q[PT*32768],tmp[PT*32768],mid[PT*12288],routed[PT*24576],weight[PT*6];
 block_q8_1 quant[PT*384];
 ActDigits digits[PT*192];
};
static PromptWork *pw;
__global__ void prompt_embed(F *hist,B *emb){
 int j=blockIdx.x*256+threadIdx.x;
 hist[j]=__uint_as_float(unsigned(emb[(j/16384)*4096+j%4096])<<16);
}
__global__ void prompt_load(PromptWork *p,F *x,F *q,F *a,F *slot,int *pos,int *cursor){
 int j=blockIdx.x*256+threadIdx.x,k=*cursor,t=k%PT;
 if(!j)dpos=pos[k];
 q[j]=p->q[t*32768+j];
 if(j<4096)x[j]=p->x[t*4096+j];
 if(j<1024)a[j]=p->qa[t*1024+j];
 if(j<512)slot[j]=p->kv[t*512+j];
}
__global__ void prompt_save(PromptWork *p,F *tmp,int *cursor){
 int j=blockIdx.x*256+threadIdx.x;
 p->tmp[(*cursor%PT)*32768+j]=tmp[j];
}
__global__ void prompt_finish(F *y,F *r,F *weights){
 int j=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
 F v=y[t*4096+j];
 for(int k=0;k<6;k++)v+=weights[t*6+k]*r[(t*6+k)*4096+j];
 y[t*4096+j]=v;
}
__global__ void prompt_hash(F *r,int *table,int *idx,F *w,int *ids){
 int t=blockIdx.x;
 table+=ids[t]*6;r+=t*256;idx+=t*6;w+=t*6;
 F sum=0;
 for(int j=0;j<6;j++){
  int id=table[j];idx[j]=id;F z=r[id];w[j]=sqrtf(fmaxf(z,0)+log1pf(expf(-fabsf(z))));sum+=w[j];
 }
 for(int j=0;j<6;j++)w[j]*=1.5f/sum;
}
static void before_attention(int i,int base,int n,HcArgs hc){
 const auto& l=L[i];F *h=history+base*16384;
 if(!i)prompt_embed<<<64*n,256,0,st>>>(h,batch_emb+base*4096);
 hc_mixes(h,l.af,l.as,l.ab,n,hc,pw->work,pw->c,st);
 hc_pre(h,pw->c,24,n,4096,pw->y,st);
 rms(pw->y,l.an,pw->x,4096,n);
 pmv<4096>(pw->x,l.qa,pw->tmp,1024,n);rms(pw->tmp,l.qn,pw->qa,1024,n);
 pmv<1024>(pw->qa,l.qb,pw->tmp,32768,n);rms(pw->tmp,ones,pw->q,512,n*64);
 pmv<4096>(pw->x,l.kv,pw->tmp,512,n);rms(pw->tmp,l.kn,pw->kv,512,n);
}
static void after_attention(int i,int base,int n,HcArgs hc,const Pool& src){
 const auto& l=L[i];F *h=history+base*16384;
 F *x=pw->x,*y=pw->y,*a=pw->mid,*b=pw->routed;
 int *ids=seq_routes+base*6;
 pmv<4096,1024>(pw->tmp,l.oa,a,8192,n);pmv<8192>(a,l.ob,y,4096,n);
 hc_post(y,h,pw->c,24,n,4096,h,st);
 hc_mixes(h,l.ff,l.fs,l.fb,n,hc,pw->work,pw->c,st);
 hc_pre(h,pw->c,24,n,4096,y,st);rms(y,l.fn,x,4096,n);
 RouterArgs ra;ra.n_expert=256;ra.n_embd=4096;ra.k=6;ra.weight_scale=1.5f;
 if(i<3){
  for(int j=0;j<n;j++)mv(x+j*4096,l.gate,pw->tmp+j*256,4096,256);
  prompt_hash<<<n,1,0,st>>>(pw->tmp,l.table,ids,pw->weight,batch_ids+base);
 }else router_bf16(x,l.gate,l.bias,n,ra,pw->tmp,ids,pw->weight,st);
 pmv<4096>(x,l.sg,a,2048,n);pmv<4096>(x,l.su,b,2048,n);
 shared_act<<<8*n,256,0,st>>>(a,b);pmv<2048>(a,l.sd,y,4096,n);
 Expert p={src.lookup,nullptr,stage,0};p.tag=src.tag;p.layer=i;
 auto d=pw->digits;auto u=pw->quant;
 quant_digits<<<16*n,256,0,st>>>(x,u,d);
 if(p.tag||can_use(i))gu<18,true,true><<<dim3(p.tag?256:128,6,n),256,0,st>>>(p,ids,u,a,d);
 else gu<18,false,true><<<dim3(256,6,n),256,0,st>>>(p,ids,u,a,d);
 quant_digits<<<48*n,256,0,st>>>(a,u,d);
 if(p.tag||can_use(i))down<18,true,true><<<dim3(p.tag?512:256,6,n),256,0,st>>>(p,ids,u,b,d);
 else down<18,false,true><<<dim3(512,6,n),256,0,st>>>(p,ids,u,b,d);
 prompt_finish<<<dim3(16,n),256,0,st>>>(y,b,pw->weight);
 hc_post(y,h,pw->c,24,n,4096,h,st);
}
