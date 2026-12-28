// Standalone comparison of the original retrieval kernel and the tiled one.
// Compile from .build using the same includes and objects as small4.dll.
#include "../native/small4.cu"
#include <random>
#include <cmath>
#include <numeric>

int main(){
 constexpr int count=51200;
 CK(cudaStreamCreate(&st));
 std::mt19937 rng(482);
 std::vector<half> h(count*128);
 std::vector<float> query(8192),weight(64),ref(count),actual(count);
 auto generate=[&](auto &values){
  float scale=1;
  for(size_t j=0;j<values.size();j++){
   if(j%32==0)scale=std::ldexp(1.0f,int(rng()%7)-5);
   float f[]={0,.5,1,1.5,2,3,4,6};
   values[j]=f[rng()%8]*scale*(rng()%2?1.f:-1.f);
  }
 };
 generate(h);generate(query);
 for(auto& x:weight)x=(int(rng()%2048)-1024)/3072.f;
 half *keys;F *a,*b,*q,*w;
 CK(cudaMalloc(&keys,h.size()*2));CK(cudaMalloc(&a,count*4));CK(cudaMalloc(&b,count*4));
 CK(cudaMalloc(&q,8192*4));CK(cudaMalloc(&w,64*4));
 CK(cudaMemcpy(keys,h.data(),h.size()*2,cudaMemcpyHostToDevice));
 CK(cudaMemcpy(q,query.data(),8192*4,cudaMemcpyHostToDevice));
 CK(cudaMemcpy(w,weight.data(),64*4,cudaMemcpyHostToDevice));
 for(int n:{513,2047,3931,50151,51199,51200}){
  int width=((n+511)/512)*512;
  set_step<<<1,1,0,st>>>(n*4-1,0);
  idx_score<<<width,256,0,st>>>(q,w,keys,a);
  rank_mma<<<width/16,256,0,st>>>(q,w,keys,b,width);
  CK(cudaStreamSynchronize(st));
  CK(cudaMemcpy(ref.data(),a,width*4,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(actual.data(),b,width*4,cudaMemcpyDeviceToHost));
  int mismatches=0;
  for(int j=0;j<width;j++)
   if(ref[j]!=actual[j] || (j<n?!std::isfinite(actual[j]):!(actual[j]<-1.e35f)))mismatches++;
  printf("%d keys, %d differences including padding\n",n,mismatches);
  if(mismatches)return 1;
 }
 return 0;
}
