#include <stdint.h>
#include <immintrin.h>
__declspec(dllexport) void repack(uint8_t* dst,const uint8_t* w,const uint8_t* sc, int n) {
 const __m128i mask = _mm_set1_epi8(15);
 for(int i=0;i<n;i++,w+=16,dst+=17){
    __m128i a = _mm_loadu_si128((const __m128i*)w);
    __m128i lo = _mm_and_si128(a,mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(a,4),mask);
    __m128i b = _mm_or_si128(_mm_unpacklo_epi8(lo,hi),_mm_slli_epi16(_mm_unpackhi_epi8(lo,hi),4));
    dst[0]=sc[i]; _mm_storeu_si128((__m128i*)(dst+1),b);
 }
}
