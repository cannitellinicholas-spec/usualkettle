// KQ3S_64 R4K4 byte parity and isolated timing. Build with C++17 on x86-64.
#include <emmintrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
#define GGML_RESTRICT __restrict__
#define GGML_ASSERT(a) do { if (!(a)) std::abort(); } while (0)
#define GGML_UNUSED(a) (void)(a)
#define GGML_TYPE_KQ3S_64 144
using ggml_half = uint16_t;
struct ggml_tensor {int type; int64_t ne[2]; void *data;};
static int64_t ggml_nrows(const ggml_tensor *t) {return t->ne[1];}
#define QK_KQ3S_64 64
typedef struct {
    ggml_half d;
    uint8_t   ql[QK_KQ3S_64 / 4]; // low 2 bits, 4 weights per byte (LSB-first)
    uint8_t   qh[QK_KQ3S_64 / 8]; // high bit (bit 2), 8 weights per byte (LSB-first)
} block_kq3s_64;
static_assert(sizeof(block_kq3s_64) == 26, "wrong kq3s_64 block size/padding");
struct block_kq3s_64x4 {
    uint8_t   lo2[64]; // 4 groups g=0..3 x 16B: byte [g*16 + r*4 + c] packs k4=0..3 low 2 bits
    uint8_t   hi1[32]; // 4 groups g=0..3 x  8B: byte [g*8 + k4*2 + (r>>1)] bit (((r&1)<<2)|c)
    ggml_half d[4];    // 8 B: 4 FP16 scales
};
static_assert(sizeof(block_kq3s_64x4) == 4 * sizeof(block_kq3s_64), "wrong kq3s_64x4 block size/padding");
static int baseline(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_KQ3S_64);
    const block_kq3s_64 * src = (const block_kq3s_64 *) data;
    block_kq3s_64x4     * dst = (block_kq3s_64x4 *) t->data;
    const int64_t nrow    = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_KQ3S_64;
    GGML_ASSERT(data_size == (size_t) nrow * (size_t) nblocks * sizeof(block_kq3s_64));
    if (t->ne[1] % 4 != 0) { return -1; }

    for (int64_t row = 0; row < nrow; row += 4) {
        for (int64_t sb = 0; sb < nblocks; ++sb) {
            block_kq3s_64x4 out;
            memset(&out, 0, sizeof(out));
            for (int r = 0; r < 4; ++r) {
                const block_kq3s_64 & in = src[(row + r) * nblocks + sb];
                out.d[r] = in.d;
                for (int g = 0; g < 4; ++g) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        for (int c = 0; c < 4; ++c) {
                            const int idx = g * 16 + k4 * 4 + c;
                            const int lo  = (in.ql[idx >> 2] >> (2 * (idx & 3))) & 3;
                            const int hi  = (in.qh[idx >> 3] >> (idx & 7)) & 1;
                            out.lo2[g * 16 + r * 4 + c] |= (uint8_t) (lo << (2 * k4));
                            if (hi) {
                                out.hi1[g * 8 + k4 * 2 + (r >> 1)] |= (uint8_t) (1u << (((r & 1) << 2) | c));
                            }
                        }
                    }
                }
            }
            *dst++ = out;
        }
    }
    return 0;
    GGML_UNUSED(data_size);
}
// Each source dword is a 4x4 array of two-bit entries in row-major order.
// Swap the low row and column address bits, then the high address bits.
// Use SSE2 only. No lookup table or instruction above the x86-64 baseline.
static inline __m128i kettle_transpose_lo2(const uint8_t * ql) {
    __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql));
    __m128i t = _mm_and_si128(_mm_xor_si128(x, _mm_srli_epi32(x, 6)), _mm_set1_epi32(0x00cc00cc));
    x = _mm_xor_si128(x, _mm_xor_si128(t, _mm_slli_epi32(t, 6)));
    t = _mm_and_si128(_mm_xor_si128(x, _mm_srli_epi32(x, 12)), _mm_set1_epi32(0x0000f0f0));
    return _mm_xor_si128(x, _mm_xor_si128(t, _mm_slli_epi32(t, 12)));
}

static inline void kettle_repack_kq3s_group(const block_kq3s_64 * src, int64_t stride, block_kq3s_64x4 * dst) {
    const auto & a = src[0];
    const auto & b = src[stride];
    const auto & c = src[2 * stride];
    const auto & d = src[3 * stride];
    const __m128i l0 = kettle_transpose_lo2(a.ql);
    const __m128i l1 = kettle_transpose_lo2(b.ql);
    const __m128i l2 = kettle_transpose_lo2(c.ql);
    const __m128i l3 = kettle_transpose_lo2(d.ql);
    const __m128i ab0 = _mm_unpacklo_epi32(l0, l1), ab1 = _mm_unpackhi_epi32(l0, l1);
    const __m128i cd0 = _mm_unpacklo_epi32(l2, l3), cd1 = _mm_unpackhi_epi32(l2, l3);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->lo2),      _mm_unpacklo_epi64(ab0, cd0));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->lo2 + 16), _mm_unpackhi_epi64(ab0, cd0));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->lo2 + 32), _mm_unpacklo_epi64(ab1, cd1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->lo2 + 48), _mm_unpackhi_epi64(ab1, cd1));

    // The last high-plane byte ends at the block boundary. Each load is
    // exactly eight bytes, including the final source block in the file.
    const __m128i ac = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(a.qh)),
                                         _mm_loadl_epi64(reinterpret_cast<const __m128i *>(c.qh)));
    const __m128i bd = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b.qh)),
                                         _mm_loadl_epi64(reinterpret_cast<const __m128i *>(d.qh)));
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i even = _mm_or_si128(_mm_and_si128(mask, ac), _mm_slli_epi16(_mm_and_si128(mask, bd), 4));
    const __m128i odd = _mm_or_si128(_mm_and_si128(mask, _mm_srli_epi16(ac, 4)), _mm_andnot_si128(mask, bd));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->hi1),      _mm_unpacklo_epi16(even, odd));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst->hi1 + 16), _mm_unpackhi_epi16(even, odd));
    dst->d[0] = a.d;
    dst->d[1] = b.d;
    dst->d[2] = c.d;
    dst->d[3] = d.d;
}

static int repack_kq3s_64_to_r4k4(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_KQ3S_64);
    const block_kq3s_64 * src = (const block_kq3s_64 *) data;
    block_kq3s_64x4     * dst = (block_kq3s_64x4 *) t->data;
    const int64_t nrow    = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_KQ3S_64;
    GGML_ASSERT(data_size == (size_t) nrow * (size_t) nblocks * sizeof(block_kq3s_64));
    if (t->ne[1] % 4 != 0) { return -1; }

    for (int64_t row = 0; row < nrow; row += 4) {
        for (int64_t sb = 0; sb < nblocks; ++sb) {
            kettle_repack_kq3s_group(src + row * nblocks + sb, nblocks, dst++);
        }
    }
    return 0;
    GGML_UNUSED(data_size);
}
using Src=block_kq3s_64;
using Dst=block_kq3s_64x4;
using Fn=int (*)(ggml_tensor*,const void*,size_t);
static std::mt19937 gen(0x4b513353);
static int checks=0;
static size_t bytes=0;

static void fill(std::vector<Src>& src) {
    for (auto& x:src) {
        x.d=static_cast<uint16_t>(gen());
        for(auto& q:x.ql) q=static_cast<uint8_t>(gen());
        for(auto& q:x.qh) q=static_cast<uint8_t>(gen());
    }
}

// A third, coordinate-based decoder checks every value against the wire input.
static bool verify(const std::vector<Src>& src, int rows, int blocks) {
    size_t count=rows*blocks/4, nb=count*sizeof(Dst);
    std::vector<Dst> base(count+2), fast(count+2);
    std::memset(fast.data(),0xab,nb+2*sizeof(Dst));
    std::memset(base.data(),0xab,nb+2*sizeof(Dst));
    ggml_tensor t{144,{blocks*64,rows},base.data()+1};
    if (baseline(&t,src.data(),nb)!=0) return false;
    t.data=fast.data()+1;
    if (repack_kq3s_64_to_r4k4(&t,src.data(),nb)!=0) return false;
    if (std::memcmp(base.data(),fast.data(),nb+2*sizeof(Dst))) return false;
    for (int row=0;row<rows;++row) for(int block=0;block<blocks;++block) {
        const Src& in=src[row*blocks+block];
        const Dst& out=fast[1+row/4*blocks+block];
        int r=row%4;
        if (in.d!=out.d[r]) return false;
        for(int i=0;i<64;++i) {
            int value=((in.ql[i/4]>>(2*(i%4)))&3) | (((in.qh[i/8]>>(i%8))&1)<<2);
            int lo=(out.lo2[i/16*16+r*4+i%4]>>(2*(i/4%4)))&3;
            int hi=(out.hi1[i/4*2+r/2]>>(r%2*4+i%4))&1;
            if ((lo+4*hi)!=value) return false;
        }
    }
    ++checks;bytes+=nb;return true;
}
static double median(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return (x[x.size()/2]+x[(x.size()-1)/2])/2;
}
static volatile unsigned sink=0;
static bool bench(int rows,int blocks,int pairs) {
    using clock=std::chrono::steady_clock;
    const size_t nb=size_t(rows)*blocks*sizeof(Src);
    std::vector<Src> input(size_t(rows)*blocks); fill(input);
    std::vector<Dst> out(size_t(rows)*blocks/4);
    ggml_tensor t{144,{blocks*64,rows},out.data()};
    auto run=[&](Fn fn){
        auto start=clock::now();
        int rc=fn(&t,input.data(),nb);
        asm volatile("" : : "r"(out.data()) : "memory");
        auto end=clock::now();
        if(rc) std::abort();
        sink+=out[gen()%out.size()].hi1[gen()%32];
        return std::chrono::duration<double>(end-start).count();
    };
    run(baseline);run(repack_kq3s_64_to_r4k4);
    std::vector<double> a,b,r;
    int wins=0;
    for (int p=0;p<pairs;++p) {
        double x,y;
        if(p&1){ y=run(repack_kq3s_64_to_r4k4); x=run(baseline);}
        else{x=run(baseline);y=run(repack_kq3s_64_to_r4k4);}
        a.push_back(x);b.push_back(y);r.push_back(x/y);wins+=x>y;
    }
    std::printf("{\"rows\":%d,\"width\":%d,\"bytes\":%zu,\"pairs\":%d,\"base_ms\":%.6f,\"fast_ms\":%.6f,\"fast_GBps\":%.4f,\"median_speedup\":%.4f,\"wins\":%d,\"ratios\":[",rows,blocks*64,nb,pairs,median(a)*1e3,median(b)*1e3,nb/median(b)/1e9,median(r),wins);
    for(int p=0;p<pairs;++p) std::printf("%s%.4f",p?",":"",r[p]);
    std::puts("]}");
    return true;
}
int main(int argc,char** argv){
    std::vector<Src> src(4);
    for (int bit=0;bit<4*26*8;++bit) {
        std::memset(src.data(),0,104);
        reinterpret_cast<unsigned char*>(src.data())[bit/8]=1u<<(bit%8);
        if(!verify(src,4,1)) {std::fprintf(stderr,"bit %d mismatch\n",bit);return 2;}
    }
    for (int f: {0,255,0xaa,0x55}) {
        std::memset(src.data(),f,104);
        if(!verify(src,4,1)) return 3;
    }
    for (int i=0;i<256;++i) {
        int rows=4*(1+gen()%9);
        int blocks=1+gen()%65;
        src.resize(rows*blocks);
        fill(src);
        if(!verify(src,rows,blocks))return 4;
    }
    std::vector<Dst> output(2);
    ggml_tensor bad{144,{64,5},output.data()};
    if(repack_kq3s_64_to_r4k4(&bad,src.data(),5*26)!=-1)return 5;
    std::printf("{\"byte_exact_cases\":%d,\"verified_bytes\":%zu,\"invalid_rows_rejected\":true}\n",checks,bytes);
    if(argc>1&&std::strcmp(argv[1],"--check-only")==0)return 0;
    return bench(4096,8,12)&&bench(4096,32,12)&&bench(32768,32,6) ? 0 : 6;
}
