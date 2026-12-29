#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gates {
constexpr int E=256, K=8, B=9;
enum class Policy { control, window, cover, mass, relax };
struct Stats {
    int layers=0, wide_layers=0, slots=0, skipped=0, before_union=0, after_union=0;
    int rescued=0;
    double mass_lost=0, min_fraction=1;
};
struct Block {
    int32_t ids[B][K]{};
    float raw[B][K]{};
    double p[B][K]{};
    bool keep[B][K]{};

    void apply(int n, Policy policy, Stats &s) {
        if(n<1 || n>B) throw std::runtime_error("invalid block width");
        std::array<int,E> freq{};
        for(int i=0;i<n;i++) {
            std::array<bool,E> seen{};
            double total=0;
            for(int j=0;j<K;j++) {
                const auto id=ids[i][j];
                const auto w=raw[i][j];
                if(id<0||id>=E||seen[id]||!std::isfinite(w)||w<0)
                    throw std::runtime_error("invalid top-8 router output");
                seen[id]=true;
                ++freq[id]; total+=w;
            }
            if(total<=0.00006104) throw std::runtime_error("top-8 mass too small");
            for(int j=0;j<K;j++) {p[i][j]=raw[i][j]/total; keep[i][j]=true;}
        }
        if(policy==Policy::mass) {
            // UK-130. Smallest sorted prefix with 90% of the existing top-8 mass.
            for(int i=0;i<n;i++) {
                double got=0;
                for(int j=0;j<K;j++) {
                    if(j&&p[i][j]>p[i][j-1]+1e-6) throw std::runtime_error("unsorted top-8");
                    keep[i][j]=(j<4 || got<.90);
                    if(keep[i][j]) got+=p[i][j];
                }
            }
        } else if(n>1&&policy==Policy::window) {
            // UK-092. Remove only low-ranked singletons in the verifier's window.
            for(int i=0;i<n;i++) for(int j=6;j<K;j++)
                keep[i][j]=(freq[ids[i][j]]>1);
        } else if(n>1&&policy==Policy::cover) {
            // UK-129. Protect heavy contributors and maximize marginal
            // per-token capped mass for each additional expert fetched.
            std::array<bool,E> in{};
            for(int i=0;i<n;i++) for(int j=0;j<K;j++)
                if(p[i][j]>=.15) in[ids[i][j]]=true;
            for(;;) {
                std::array<double,E> gain{};
                bool full=true;
                for(int i=0;i<n;i++) {
                    double need=.86;
                    for(int j=0;j<K;j++) if(in[ids[i][j]]) need-=p[i][j];
                    if(need>1e-9) {
                        full=false;
                        for(int j=0;j<K;j++) if(!in[ids[i][j]])
                            gain[ids[i][j]]+=std::min(p[i][j],need);
                    }
                }
                if(full) break;
                auto best=std::max_element(gain.begin(),gain.end());
                if(*best<=0) throw std::runtime_error("unreachable cover target");
                in[best-gain.begin()]=true;
            }
            for(int i=0;i<n;i++) for(int j=0;j<K;j++) keep[i][j]=in[ids[i][j]];
        }
        ++s.layers;
        s.wide_layers+=n>1;
        std::array<bool,E> kept{};
        for(int i=0;i<n;i++) {
            double frac=0;
            for(int j=0;j<K;j++) {
                ++s.slots;
                if(!keep[i][j]) {
                    ++s.skipped; raw[i][j]=0; ids[i][j]=-1;
                } else {
                    frac+=p[i][j];
                    kept[ids[i][j]]=true;
                    if(n>1&&j>=6&&freq[ids[i][j]]>1) ++s.rescued;
                }
            }
            if(frac<=0) throw std::runtime_error("empty route");
            s.mass_lost+=std::max(0.,1.-frac);
            s.min_fraction=std::min(s.min_fraction,frac);
        }
        for(int e=0;e<E;e++) {
            s.before_union+=freq[e]>0;
            s.after_union+=kept[e];
        }
    }
};
inline bool near_miss(float top, float proposed) {
    return std::isfinite(top)&&std::isfinite(proposed)&&top>=proposed&&top-proposed<=.25f;
}
}
