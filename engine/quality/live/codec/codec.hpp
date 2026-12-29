#pragma once
// Independent research wire formats. All groups are byte aligned and little endian.
// Each tensor uses one format. The codebook and routing are external parameters.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace uk {
inline void require(bool ok, const char *s) { if (!ok) throw std::runtime_error(s); }
enum Kind { DM, LEVELS, SUB, MIX };
struct Format {
    const char *name;
    Kind kind;
    int bits, group;
    std::array<int,8> levels = {};
    int passes = 0, sbits = 0;
    int bytes() const {
        if(kind==MIX) return 2*26+34;
        return 2+(kind==DM?2:0)+(bits*group+sbits*(group/32))/8;
    }
};
static const Format formats[] = {
    {"001",DM,3,32}, {"002",DM,2,32}, {"003",DM,3,64}, {"004",DM,3,128},
    {"006max",LEVELS,3,64,{5,21,41,57}}, {"006ls",LEVELS,3,64,{5,21,41,57},5},
    {"007",SUB,3,512,{1,3,5,7},0,8}, {"008",SUB,3,128,{1,3,5,7},0,4},
    {"009max",LEVELS,3,64,{1,5,9,13}}, {"009ls",LEVELS,3,64,{1,5,9,13},5},
    {"010amax",LEVELS,3,64,{3,9,17,27}}, {"010als",LEVELS,3,64,{3,9,17,27},5},
    {"010bmax",LEVELS,3,64,{5,17,33,53}}, {"010bls",LEVELS,3,64,{5,17,33,53},5},
    {"012amax",LEVELS,2,128,{17,57}}, {"012als",LEVELS,2,128,{17,57},5},
    {"012bmax",LEVELS,2,128,{13,57}}, {"012bls",LEVELS,2,128,{13,57},5},
    {"015",SUB,2,256,{9,31},0,6}, {"016",MIX,0,256}
};
inline Format find(const std::string &s) {
    for(auto f : formats) if(s == f.name) return f;
    throw std::runtime_error("unknown format: "+s);
}
inline float put16(uint8_t *p, float a) {
    uint16_t h=_cvtss_sh(a,_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    require((h&0x7c00)!=0x7c00,"FP16 overflow");
    p[0]=uint8_t(h); p[1]=uint8_t(h>>8);
    return _cvtsh_ss(h);
}
inline float get16(const uint8_t *p) { return _cvtsh_ss(p[0]+256*p[1]); }
inline void put(uint8_t *p, int bits, int i, int q) {
    int j=bits*i/8,s=(bits*i)%8;
    p[j]|=uint8_t(q<<s);
    if(s+bits>8) p[j+1]|=uint8_t(q>>(8-s));
}
inline int get(const uint8_t *p, int bits, int i) {
    int j=bits*i/8,s=(bits*i)%8,v=p[j]>>s;
    if(s+bits>8) v|=p[j+1]<<(8-s);
    return v&((1<<bits)-1);
}
inline int near(const Format &f, float a, float d) {
    int n=1<<(f.bits-1), j=0;
    float x=std::fabs(a)/(d==0 ? 1:d);
    while(j+1<n && 2*x>f.levels[j]+f.levels[j+1]) ++j;
    return j+(a<0 ? n:0);
}
inline int level(const Format &f, int q) {
    int n=1<<(f.bits-1);
    return q<n ? f.levels[q]:-f.levels[q-n];
}
inline float peak(const float *x, int n) {
    float m=0;
    for(int i=0;i<n;i++) m=std::max(m,std::fabs(x[i]));
    return m;
}
// MIX is two KQ3S_64 blocks followed by one KQ2_128S in every row segment.
// The 3-bit blocks use separate 2-bit and high planes, matching the engine.
inline void mix_encode(const float *x, uint8_t *p) {
    for(int b=0;b<2;b++,p+=26,x+=64) {
        float d=put16(p,peak(x,64)/3.5f);
        for(int j=0;j<64;j++) {
            int q=std::clamp(int(std::lrint(x[j]*(d>0?1.f/d:0)+3.5f)),0,7);
            put(p+2,2,j,q&3); put(p+18,1,j,q>>2);
        }
    }
    float d=put16(p,peak(x,128)/31.f);
    constexpr int k[]={-31,-9,9,31};
    for(int j=0;j<128;j++) {
        int best=0;
        for(int q=1;q<4;q++) if(std::fabs(x[j]-d*k[q])<std::fabs(x[j]-d*k[best])) best=q;
        put(p+2,2,j,best);
    }
}
inline void mix_decode(const uint8_t *p, float *x) {
    for(int b=0;b<2;b++,p+=26,x+=64)
        for(int j=0;j<64;j++) x[j]=get16(p)*(get(p+2,2,j)+4*get(p+18,1,j)-3.5f);
    constexpr int k[]={-31,-9,9,31};
    for(int j=0;j<128;j++) x[j]=get16(p)*k[get(p+2,2,j)];
}
inline void pack(const Format &f, const float *x, uint8_t *p) {
    std::memset(p,0,f.bytes());
    if(f.kind==MIX) return mix_encode(x,p);
    if(f.kind==DM) {
        auto mm=std::minmax_element(x,x+f.group);
        int m=(1<<f.bits)-1;
        float a=put16(p+2,*mm.first);
        float d=put16(p,(*mm.second-a)/m);
        for(int i=0;i<f.group;i++) {
            int q=std::clamp(int(std::lrint((x[i]-a)/(d==0 ? 1:d))),0,m);
            put(p+4,f.bits,i,q);
        }
        return;
    }
    int last=f.levels[(1<<(f.bits-1))-1];
    float d=peak(x,f.group)/last;
    if(f.kind==SUB) {
        int maxs=(1<<f.sbits)-1;
        float base=put16(p,peak(x,f.group)/(last*maxs));
        auto q=p+2+(f.group/32)*f.sbits/8;
        for(int b=0;b<f.group/32;b++) {
            int scale=base==0 ? 1:std::clamp(int(std::lrint(peak(x+b*32,32)/(last*base))),1,maxs);
            put(p+2,f.sbits,b,scale);
            for(int i=b*32;i<(b+1)*32;i++) put(q,f.bits,i,near(f,x[i],base*scale));
        }
        return;
    }
    if(f.passes) d*=.85f;
    for(int a=0;a<f.passes;a++) {
        float num=0,den=0;
        for(int i=0;i<f.group;i++) {
            int l=level(f,near(f,x[i],d)); num+=x[i]*l; den+=l*l;
        }
        d=num/den;
    }
    d=put16(p,d);
    for(int i=0;i<f.group;i++) put(p+2,f.bits,i,near(f,x[i],d));
}
inline void unpack(const Format &f, const uint8_t *p, float *x) {
    if(f.kind==MIX) return mix_decode(p,x);
    float d=get16(p);
    if(f.kind==DM) {
        float a=get16(p+2);
        for(int i=0;i<f.group;i++) x[i]=a+d*get(p+4,f.bits,i);
    } else {
        auto q=p+2+(f.group/32)*f.sbits/8;
        for(int i=0;i<f.group;i++) {
            int sub=f.sbits ? get(p+2,f.sbits,i/32):1;
            x[i]=(d*sub)*level(f,get(q,f.bits,i));
        }
    }
}
inline std::vector<uint8_t> encode(const Format &f, const std::vector<float> &x) {
    require(!x.empty() && x.size()%f.group==0,"bad group count");
    for(float a:x) require(std::isfinite(a),"nonfinite input");
    std::vector<uint8_t> p(x.size()/f.group*f.bytes());
    for(size_t j=0;j<x.size()/f.group;j++) pack(f,x.data()+j*f.group,p.data()+j*f.bytes());
    return p;
}
inline std::vector<float> decode(const Format &f, const std::vector<uint8_t> &p) {
    require(!p.empty() && p.size()%f.bytes()==0,"incomplete block");
    std::vector<float> x(p.size()/f.bytes()*f.group);
    for(size_t j=0;j<p.size()/f.bytes();j++) unpack(f,p.data()+j*f.bytes(),x.data()+j*f.group);
    for(float a:x) require(std::isfinite(a),"nonfinite decoded value");
    return x;
}
}
