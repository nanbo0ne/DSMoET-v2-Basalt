// Small set of constant-shape graphs; token id, ring indices and lengths
// are computed on-device. No graph is shared between context-size buckets.
static __device__ int dpos,did;
__global__ void set_step(int t,int id){dpos=t;did=id;}
__device__ int count_keys(int r){return min(dpos+1,128)+(r?min((dpos+1)/r,r==4?512:8192):0);}
__global__ void ring_store(const F* z,F *ring){
 int j=threadIdx.x;ring[(dpos%128)*512+j]=z[j];
}
__global__ void put_proj(F *u,F *v,F *kv,F *gate,const F *ape,int ratio){
 int j=threadIdx.x,w=blockDim.x,offset=(dpos%(ratio==4?8:128))*w+j;
 kv[offset]=u[j];gate[offset]=v[j]+ape[(dpos%ratio)*w+j];
}
__global__ void put_row(F *x,half *dest,int ratio){
 int j=threadIdx.x;dest[(dpos/ratio)*blockDim.x+j]=__float2half(x[j]);
}
__global__ void assemble(const F *recent,const half *comp,int *idx,F *dst,int r){
 int n=count_keys(r),nr=min(dpos+1,128);
 int row=blockIdx.x;if(row>=n)return;
 int j=threadIdx.x;
 if(row<nr){
  ((float2*)dst)[row*256+j]=((const float2*)recent)[row*256+j];
 }else{
  int k=idx?idx[row-nr]:(row-nr);
  ((float2*)dst)[row*256+j]=__half22float2(((const half2*)comp)[k*256+j]);
 }
}

