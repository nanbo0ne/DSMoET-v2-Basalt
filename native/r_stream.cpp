#include "transfer.cpp"
#include <atomic>
// Each OpenMP lane copies disjoint 192 KiB tiles. Signal completion only
// after streaming stores are visible. One long-lived team per layer miss.
extern "C" void push_tiles(unsigned char *buf,unsigned char *const *file,unsigned char *const *alt,int bytes,int mask,const int *ids,int workers,int *ready,int stamp){
 const int chunk=192*1024;
 const int n=bytes/chunk;
 #pragma omp parallel num_threads(workers)
 {
  const int lane=omp_get_thread_num(),nt=omp_get_num_threads();
  for(int e=0;e<6;e++){
   if(!(mask&(1<<e)))continue;
   auto narrow=alt[ids[e]];
   int count=narrow?36:n;
   for(int k=lane;k<count;k+=nt){
    const unsigned char *src=(narrow?narrow:file[ids[e]])+size_t(k)*chunk;
    unsigned char *dst=buf+e*bytes+k*chunk;
    for(int j=0;j<chunk;j+=128){
     auto a=(const __m256i*)(src+j);
     auto b=(__m256i*)(dst+j);
     _mm256_stream_si256(b,_mm256_load_si256(a));
     _mm256_stream_si256(b+1,_mm256_load_si256(a+1));
     _mm256_stream_si256(b+2,_mm256_load_si256(a+2));
     _mm256_stream_si256(b+3,_mm256_load_si256(a+3));
    }
    _mm_sfence();
    _InterlockedExchange((volatile long*)(ready+e*68+k),stamp);
   }
  }
 }
}
