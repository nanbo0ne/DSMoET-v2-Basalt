#include <immintrin.h>
#include <omp.h>
#include <cstdint>
// Copy file-backed experts one at a time to a page-locked DMA buffer.
// A new transfer can start once omp's barrier and every SFENCE has finished.
extern "C" void bounce(unsigned char *dst,const unsigned char *src,int bytes,int workers){
 #pragma omp parallel num_threads(workers)
 {
  const int lane=omp_get_thread_num(),n=omp_get_num_threads(),blocks=bytes/256;
  int lo=(blocks*lane)/n,hi=(blocks*(lane+1))/n;
  for(int j=lo;j<hi;j++){
   const __m256i* from=reinterpret_cast<const __m256i*>(src+j*256);
   __m256i* to=reinterpret_cast<__m256i*>(dst+j*256);
   _mm256_stream_si256(to,_mm256_load_si256(from));
   _mm256_stream_si256(to+1,_mm256_load_si256(from+1));
   _mm256_stream_si256(to+2,_mm256_load_si256(from+2));
   _mm256_stream_si256(to+3,_mm256_load_si256(from+3));
   _mm256_stream_si256(to+4,_mm256_load_si256(from+4));
   _mm256_stream_si256(to+5,_mm256_load_si256(from+5));
   _mm256_stream_si256(to+6,_mm256_load_si256(from+6));
   _mm256_stream_si256(to+7,_mm256_load_si256(from+7));
  }
  _mm_sfence();
 }
}
