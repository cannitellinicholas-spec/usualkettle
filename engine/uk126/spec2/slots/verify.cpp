#include "common.h"
#include <iostream>
#include <stdexcept>
using namespace std;
int main() {
    common_params_speculative sp;
    using T=common_speculative_type;
    const T M=COMMON_SPECULATIVE_TYPE_DRAFT_MTP, S=COMMON_SPECULATIVE_TYPE_KETTLE_SAM, N=COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    const T neural[]={M,COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
        COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR};
    int checks=0,changed=0;
    for(int m:{1,3,8,12}) for(int s:{1,3,8,12}) for(int n:{1,3,8,9,48,256}){
        sp.draft.n_max=m;sp.kettle_sam.n_max=s;sp.ngram_simple.size_m=n;
        for(auto kind:neural) for(int mask=0;mask<8;mask++){
            sp.types.clear();
            if(mask&1)sp.types.push_back(kind);
            if(mask&2)sp.types.push_back(S);
            if(mask&4)sp.types.push_back(N);
            const int old=(mask&1)?m:((mask&2)?s:0);
            const int want=max({old,((mask&4)&&n<=8)?n:0,((mask&2)&&s<=8)?s:0});
            if(!(want>=old && (want<=8||want==old)))throw runtime_error("bound");
            for(int i=0;i<2;i++){
                const int got=sp.need_n_rs_seq();
                if(got!=(PATCHED?want:old))throw runtime_error("config regression");
                checks++;changed+=got!=old;
                reverse(sp.types.begin(),sp.types.end());
            }
        }
    }
    cout<<"{\"candidate\":"<<PATCHED<<",\"checks\":"<<checks<<",\"changed\":"<<changed<<"}"<<endl;
}
