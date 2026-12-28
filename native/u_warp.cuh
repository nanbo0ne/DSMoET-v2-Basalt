// One warp owns a layer cache. Matches are protected before the first eviction.
// Ties go to the smallest slot, just like the single-thread implementation.
__device__ __forceinline__ void select_recent(Recency* r,int *ids,int *z,int count){
 int j=threadIdx.x;
 int clock=r->clock+1;
 int tag=r->tag[j],age=j<count?r->stamp[j]:0x7fffffff;
 #pragma unroll
 for(int e=0;e<6;e++){
  bool hit=j<count&&z[e]==-2&&tag==ids[e]+1;
  unsigned mask=__ballot_sync(0xffffffff,hit);
  if(hit)age=clock;
  if(mask)z[e]=__ffs(mask)-1;
 }
 #pragma unroll
 for(int e=0;e<6;e++){
  if(z[e]!=-2)continue;
  int old=__reduce_min_sync(0xffffffff,age);
  // Every available row is in use by this step: stream into a per-expert
  // temporary row. The next layer starts only after both projections finish.
  if(old==clock){z[e]=64+e;continue;}
  int victim=__ffs(__ballot_sync(0xffffffff,age==old))-1;
  if(j==victim){age=clock;tag=ids[e]+1;}
  z[e]=victim+32;
 }
 __syncwarp();
 if(j<count){r->stamp[j]=age;r->tag[j]=tag;}
 if(!j)r->clock=clock;
}
