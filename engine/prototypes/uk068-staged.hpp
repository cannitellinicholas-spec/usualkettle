#pragma once
// Isolated AVX2/F16C experiment for KAT 2048-wide F32 activations, epsilon=1e-6.
// Include after ggml-cpu/quants.h in a C++17 TU using GGML_COMMON_DECL_C.
// Input x, weight w and output buffers must be disjoint. A false return makes
// the entire destination invalid. Do not reuse a partially filled output.
#include <immintrin.h>
#include <type_traits>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <cstdint>
namespace uk068 {
constexpr float ep=1e-6f;
inline void squares(__m256 v,__m256d &a,__m256d &b){
    __m256 f=_mm256_mul_ps(v,v);
    a=_mm256_add_pd(a,_mm256_cvtps_pd(_mm256_castps256_ps128(f)));
    b=_mm256_add_pd(b,_mm256_cvtps_pd(_mm256_extractf128_ps(f,1)));
}
inline float inverse(__m256d a,__m256d b,int n){
    double u[4];_mm256_storeu_pd(u,_mm256_add_pd(a,b));
    return 1.f/sqrtf(float((u[0]+u[1]+u[2]+u[3])/n)+ep);
}
inline float vecmax(__m256 v){
    __m128 a=_mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    a=_mm_max_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_max_ss(a,_mm_movehdup_ps(a)));
}
static inline __m256 abs8(__m256 v){return _mm256_andnot_ps(_mm256_set1_ps(-0.f),v);}
static inline __m256i pack32(__m256 *v,__m256 inv){
    auto a=_mm256_cvtps_epi32(_mm256_mul_ps(v[0],inv));
    auto b=_mm256_cvtps_epi32(_mm256_mul_ps(v[1],inv));
    auto c=_mm256_cvtps_epi32(_mm256_mul_ps(v[2],inv));
    auto d=_mm256_cvtps_epi32(_mm256_mul_ps(v[3],inv));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(a,b),_mm256_packs_epi32(c,d)),_mm256_setr_epi32(0,4,1,5,2,6,3,7));
}
// staged path matches the engine's x * scale * gamma multiplication order.
template<class Block> bool staged(const float *x,const float *w,Block *out,int n){
    static_assert(std::is_same_v<Block,block_q8_K>||std::is_same_v<Block,block_q8_1>);
    if(n!=2048||!x||!w||!out||_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST)return false;
    constexpr bool k=std::is_same<Block,block_q8_K>::value;
    constexpr int stride=k?256:32;
    __m256d a=_mm256_setzero_pd(),b=a;
    __m256 invalid=_mm256_setzero_ps();
    {
        for(int i=0;i<n;i+=8)squares(_mm256_loadu_ps(x+i),a,b);
    }
    const float rms=inverse(a,b,n);
    if(!(rms>0&&std::isfinite(rms)))return false;
    const __m256 scale=_mm256_set1_ps(rms);
    for(int t=0;t<n/stride;t++){
        auto &o=out[t];__m256 v[stride/8];
        __m256 peak=_mm256_setzero_ps();
        for(int j=0;j<stride/8;j++){
            const int id=t*stride+j*8;
            __m256 u=_mm256_loadu_ps(x+id);
            v[j]=_mm256_mul_ps(_mm256_mul_ps(u,scale),_mm256_loadu_ps(w+id));
            __m256 av=abs8(v[j]);
            invalid=_mm256_or_ps(invalid,_mm256_cmp_ps(av,_mm256_set1_ps(FLT_MAX),_CMP_NLE_UQ));
            peak=_mm256_max_ps(peak,av);
        }
        float m=vecmax(peak);
        if(m==0){memset(&o,0,sizeof(o));continue;}
        // N047 boundary includes normal FP32 inputs where 127/max still overflows.
        if(!(m>127.f/FLT_MAX))return false;
        if constexpr(k){
            for(int j=0;j<stride/8;j++){
                int mask=_mm256_movemask_ps(_mm256_cmp_ps(abs8(v[j]),_mm256_set1_ps(m),_CMP_EQ_OQ));
                if(mask){float tmp[8];_mm256_storeu_ps(tmp,v[j]);m=tmp[__builtin_ctz(mask)];break;}
            }
        }
        const float inv=(k?-127.f:127.f)/m;
        const float d=k?1.f/inv:m/127.f;
        int sum=0;
        for(int j=0;j<stride/32;j++){
            auto packed=pack32(v+4*j,_mm256_set1_ps(inv));
            _mm256_storeu_si256((__m256i*)(o.qs+32*j),packed);
            auto s=_mm256_maddubs_epi16(_mm256_set1_epi8(1),packed);
            s=_mm256_hadd_epi16(s,s);s=_mm256_hadd_epi16(s,s);s=_mm256_hadd_epi16(s,s);
            int16_t l=(int16_t)_mm256_extract_epi16(s,0),h=(int16_t)_mm256_extract_epi16(s,8);
            if constexpr(k){o.bsums[2*j]=l;o.bsums[2*j+1]=h;}else sum=l+h;
        }
        if constexpr(k)o.d=d;
        else {o.d=_cvtss_sh(d,0);o.s=_cvtss_sh(d*sum,0);if(o.d==0||(o.s&0x7c00)==0x7c00||o.d>=0x7c00)return false;}
    }
    if(_mm256_movemask_ps(invalid))return false;
    return true;
}
} // namespace uk068
