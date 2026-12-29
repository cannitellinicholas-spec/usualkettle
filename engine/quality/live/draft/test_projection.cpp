#include "projection.h"
#include <cassert>
#include <cstdio>
int main() {
    for(int n:{16384,32768,draft::vocab}) {
        auto ids=draft::choose(n);
        assert(int(ids.size())==n&&std::is_sorted(ids.begin(),ids.end()));
        assert(std::adjacent_find(ids.begin(),ids.end())==ids.end());
        for(int id:fit_order) assert(std::binary_search(ids.begin(),ids.end(),id));
        std::vector<float> src(draft::vocab,5.f),dst(draft::vocab,-INFINITY);
        for(int i=0;i<n;i++) dst[ids[i]]=src[i]=float(i)*.001f;
        draft::scatter(src.data(),ids);
        assert(src==dst);
    }
    puts("PASS shortlist sets and expansion to all 248320 token IDs");
}
