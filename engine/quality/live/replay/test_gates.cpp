#include "gates.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
using namespace gates;
static Block make() {
    Block b;
    for(int i=0;i<B;i++) for(int j=0;j<K;j++) {
        b.ids[i][j]=i*K+j;
        b.raw[i][j]=float(8-j)/80;
    }
    return b;
}
static bool invalid(Block b, Policy p, int n=1) {
    Stats s;
    try { b.apply(n,p,s); return false; } catch(const std::runtime_error &) {return true;}
}
int main() {
    Stats s;
    auto a=make();
    a.apply(2,Policy::control,s);
    assert(s.before_union==16&&s.after_union==16&&s.skipped==0);
    auto b=make(); b.ids[1][0]=7;
    s={}; b.apply(2,Policy::window,s);
    assert(s.skipped==3 && s.before_union==15 && s.after_union==12);
    assert(b.ids[0][6]==-1&&b.raw[0][6]==0&&b.ids[0][7]==7&&b.ids[1][0]==7);
    auto c=make(); s={}; c.apply(1,Policy::mass,s);
    assert(s.skipped==2&&s.min_fraction>.91&&s.min_fraction<.92);
    c=make(); c.raw[0][0]=5;
    s={};c.apply(1,Policy::mass,s);assert(s.skipped==4);
    auto d=make();d.ids[1][0]=7; s={};d.apply(2,Policy::cover,s);
    assert(s.min_fraction>=.86&&s.skipped>0&&d.ids[0][7]==7&&d.ids[1][0]==7);
    auto f=make();f.raw[0][0]=-1;assert(invalid(f,Policy::cover));
    f=make();f.raw[0][0]=std::numeric_limits<float>::quiet_NaN();assert(invalid(f,Policy::mass));
    f=make();f.ids[0][0]=1;assert(invalid(f,Policy::control));
    f=make();f.ids[0][0]=E;assert(invalid(f,Policy::window));
    assert(invalid(make(),Policy::window,B+1)&&invalid(make(),Policy::control,0));
    assert(near_miss(4.f,3.75f)&&!near_miss(4.f,3.749f)&&!near_miss(4.f,5.f));
    std::mt19937 rng(68721);
    for(int trial=0;trial<500;trial++) {
        auto r=make();
        const int n=1+rng()%B;
        for(int i=0;i<n;i++) {
            int ids[40]; for(int j=0;j<40;j++) ids[j]=j;
            std::shuffle(ids,ids+40,rng);
            for(int j=0;j<K;j++) {
                r.ids[i][j]=ids[j];
                r.raw[i][j]=float(1+rng()%1000)/10000;
            }
            std::sort(r.raw[i],r.raw[i]+K,std::greater<float>());
        }
        for(auto policy:{Policy::control,Policy::window,Policy::cover,Policy::mass,Policy::relax}) {
            auto q=r;Stats z; q.apply(n,policy,z);
            int dropped=0;
            for(int i=0;i<n;i++) for(int j=0;j<K;j++) {
                if(q.ids[i][j]<0) {
                    ++dropped;
                    assert(q.raw[i][j]==0);
                    if(policy==Policy::cover) assert(q.p[i][j]<.15);
                    if(policy==Policy::mass) assert(j>=4);
                    if(policy==Policy::window) assert(j>=6);
                } else assert(q.raw[i][j]==r.raw[i][j]&&q.ids[i][j]==r.ids[i][j]);
            }
            assert(z.after_union<=z.before_union&&z.slots==n*K&&z.skipped==dropped);
            if(policy==Policy::mass) assert(z.min_fraction>=.9-1e-9);
            if(policy==Policy::cover) assert(z.min_fraction>=.86-1e-9);
            if(policy==Policy::control||policy==Policy::relax||(n==1&&policy!=Policy::mass)) assert(dropped==0);
        }
    }
    puts("PASS deterministic, malformed and 2500 randomized gate blocks");
}
