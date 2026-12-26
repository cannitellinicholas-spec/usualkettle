#pragma once
// Offline C++17 reference for the quantizer, not a llama.cpp CLI patch.
// Inputs are finite, h >= 0, in coding coordinates. Do not use -ffast-math.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace trueline_rd {
using byte = std::uint8_t;
using Vec8 = std::array<double,8>;
constexpr double inf = std::numeric_limits<double>::infinity();
inline double sq(double x) { return x*x; }
inline void scale_column(double w, double h, double s, double &y, double &g) {
    if (!(s>0 && h>=0 && std::isfinite(w) && std::isfinite(h) && std::isfinite(s)))
        throw std::invalid_argument("bad weight, imatrix or scale");
    y=w*s; g=h/(s*s); // inference input must be x/s
}
// Positive binary16 bit patterns, including subnormals and 0, excluding Inf/NaN.
inline double half(unsigned b) {
    assert(b<0x7c00);
    int e=int(b>>10), t=int(b&1023);
    return e ? std::ldexp(1024+t,e-25) : std::ldexp(t,-24);
}
constexpr int book3[8]={5,-57,41,-21,21,-41,57,-5};
struct KQ { double loss=inf; unsigned fp16=0; std::array<byte,64> code{}; };
inline KQ kq3c(const double *w,const double *h) {
    // The nearest magnitude switches at |w|/13, /31 and /49.
    std::vector<double> t{0.,65504.};
    for(int j=0;j<64;j++) for(int m:{13,31,49})
        t.push_back(std::min(65504.,std::abs(w[j])/m));
    std::sort(t.begin(),t.end());
    t.erase(std::unique(t.begin(),t.end()),t.end());
    auto closest=[](double x,double s){
        int k=0;
        for(int a=1;a<8;a++)
            if(std::abs(x-s*book3[a])<std::abs(x-s*book3[k])) k=a;
        return k;
    };
    KQ best;
    for(unsigned p=1;p<t.size();p++) {
        double mid=(t[p]+t[p-1])/2, num=0,den=0;
        for(int j=0;j<64;j++) {
            double q=book3[closest(w[j],mid)];
            num+=h[j]*w[j]*q; den+=h[j]*q*q;
        }
        double target=std::clamp(den?num/den:0.,t[p-1],t[p]);
        unsigned lo=0,hi=0x7bff;
        while(lo<hi) {
            unsigned m=(lo+hi)/2;
            if(half(m)<target) lo=m+1; else hi=m;
        }
        for(unsigned b:{lo?lo-1:0u,lo}) {
            KQ cand; cand.fp16=b; cand.loss=0;
            double s=half(b);
            for(int j=0;j<64;j++) {
                int k=closest(w[j],s); cand.code[j]=byte(k);
                cand.loss+=h[j]*sq(w[j]-s*book3[k]);
            }
            if(cand.loss<best.loss) best=cand;
        }
    }
    return best;
}
inline std::array<byte,208> pack_r8k4(const std::array<KQ,8>& rows) {
    std::array<byte,208> dst{};
    for(int r=0;r<8;r++) {
        dst[2*r]=byte(rows[r].fp16); dst[2*r+1]=byte(rows[r].fp16>>8);
        for(int k=0;k<64;k++) for(int plane=0;plane<3;plane++) {
            int b=4*r+k%4;
            dst[16+12*(k/4)+4*plane+b/8]|=byte(((rows[r].code[k]>>plane)&1)<<(b%8));
        }
    }
    return dst; // reserve any SIMD over-read guard separately at buffer end
}
struct Lattice { double loss=inf; Vec8 point{}; };
inline Lattice wagner(const double *w,const double *h,double scale) {
    if(!(scale>0)) throw std::invalid_argument("scale");
    Lattice best;
    for(double a:{0.,.5}) {
        Lattice c; c.loss=0; double parity=0,delta=inf,step=1; int flip=0;
        for(int j=0;j<8;j++) {
            double y=w[j]/scale-a, n=std::round(y), r=y-n;
            c.point[j]=n+a; parity+=n;
            double penalty=h[j]*(1-2*std::abs(r));
            if(penalty<delta) {delta=penalty; flip=j; step=r<0?-1:1;}
        }
        if(std::fmod(parity,2.)!=0.) c.point[flip]+=step;
        for(int j=0;j<8;j++) {
            c.point[j]*=scale; c.loss+=h[j]*sq(w[j]-c.point[j]);
        }
        if(c.loss<best.loss) best=c;
    }
    return best; // unbounded E8 only; do NOT truncate to 16 bits
}
// A finite wire book must be passed in decoder index order, unscaled.
inline unsigned finite_e8(const double *w,const double *h,double s,
                          const Vec8 *book,unsigned count,double &loss) {
    if(!count || !book || !(s>0)) throw std::invalid_argument("book");
    unsigned winner=0; loss=inf;
    for(unsigned i=0;i<count;i++) {
        double d=0;
        for(int j=0;j<8;j++) d+=h[j]*sq(w[j]-s*book[i][j]);
        if(d<loss) {loss=d; winner=i;}
    }
    return winner;
}
constexpr int mult[8]={3,4,5,6,7,8,11,16};
inline double emission(unsigned e) {
    constexpr int lv[16]={-87,-66,-52,-40,-30,-21,-12,-4,4,12,21,30,40,52,66,87};
    unsigned z=(405*e)&1023;
    return lv[(z^(z>>4)^(z>>6))&15]/32.;
}
struct TC { double loss=inf; byte scale=0; std::array<byte,16> payload{}; };
inline TC tc64(const double *w,const double *h,unsigned row_rms_fp16) {
    TC best;
    for(int m=0;m<8;m++) {
        double s=half(row_rms_fp16)*mult[m]/8.;
        std::array<double,256> v,u; v.fill(inf); v[0]=0;
        byte back[64][256]{};
        for(int t=0;t<64;t++) {
            u.fill(inf);
            for(unsigned e=0;e<1024;e++) {
                unsigned j=e&255;
                double d=v[e>>2]+h[t]*sq(w[t]-s*emission(e));
                if(d<u[j]) {u[j]=d;back[t][j]=byte(e>>8);}
            }
            v=u;
        }
        unsigned j=unsigned(std::min_element(v.begin(),v.end())-v.begin());
        if(v[j]<best.loss) {
            best.loss=v[j]; best.scale=byte(m); best.payload.fill(0);
            for(int t=63;t>=0;t--) {
                best.payload[t/4]|=byte((j&3)<<(6-2*(t%4)));
                j=(j+256u*back[t][j])>>2;
            }
        }
    }
    return best; // store 3-bit scale in separate little-endian scale plane
}
} // namespace trueline_rd

#ifdef TRUELINE_RD_TEST
#include <cstdio>
int main() {
    using namespace trueline_rd;
    double w[64],h[64];
    for(int i=0;i<64;i++){w[i]=((i*37)%113-54)/19.;h[i]=((i*13)%31+1)/8.;}
    KQ k=kq3c(w,h); Lattice l=wagner(w,h,1.); TC t=tc64(w,h,0x3c00);
    std::array<KQ,8> rows;
    for(int r=0;r<8;r++){
        rows[r]=k;
        for(byte &v:rows[r].code) v=(v+r)&7;
    }
    auto p=pack_r8k4(rows);
    for(int r=0;r<8;r++) for(int j=0;j<64;j++) {
        int b=4*r+j%4, code=0;
        for(int a=0;a<3;a++) code|=((p[16+12*(j/4)+4*a+b/8]>>(b%8))&1)<<a;
        assert(code==rows[r].code[j]);
    }
    std::printf("%.17g %.17g %.17g %.17g %d ",k.loss,half(k.fp16),l.loss,t.loss,int(t.scale));
    for(byte v:t.payload) std::printf("%02x",unsigned(v));
    std::puts("");
}
#endif
