// Single-sequence CPU-only greedy replay. Follows examples/speculative-simple
// using the common server draft chain and partial rollback on recurrent state.
#include "llama.h"
#include "common.h"
#include "speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "ngram-map.h"
#include "log.h"
llama_tokens probe_simple_stock(
        const common_ngram_simple_config & config,
        const llama_tokens & tokens, llama_token sampled) {

    // Simple implementation of self-speculative decoding without a draft model.
    //
    const size_t cur_len = tokens.size();

    const size_t n_draft_min = config.size_ngram; // size of n-gram to lookup in token history
    const size_t n_draft_max = config.size_mgram; // the m-gram following the found n-gram is used for draft

    // vector for tokens we want to verify.
    // return empty vector if there is no match.
    llama_tokens draft_tokens;

    // We need at least n_draft_min + n_draft_max + 1 tokens.
    if (cur_len <= static_cast<size_t>(n_draft_min + n_draft_max + 1)) {
        return draft_tokens;
    }

    // pattern search
    llama_tokens pattern;
    pattern.reserve(n_draft_min);
    for (size_t j = cur_len - n_draft_min + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled); // add the last token to the pattern

    size_t match_pos = 0; // we ignore position 0, position 0 == no match
                          // search backwards, but skip the current match (we are currently there)
    for (size_t j = cur_len - n_draft_min - 1; j > 0; --j) {
        bool match = true;
        for (size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft_tokens;
    }

    const size_t copy_max = std::min(
            n_draft_max,
            cur_len - (match_pos + n_draft_min)
            );
    if (copy_max < n_draft_min) {
        return draft_tokens;
    }
    LOG_DBG("%s: #tokens = %zu: found matching pattern at pos %zu, length %zu, draft length %zu\n",
            __func__, cur_len,
            match_pos, pattern.size(), copy_max);

    draft_tokens.reserve(copy_max);
    for (size_t j = 0; j < copy_max; ++j) {
        draft_tokens.push_back(tokens[match_pos + n_draft_min + j]);
    }
    return draft_tokens;
}


llama_tokens probe_simple_fixed(
        const common_ngram_simple_config & config,
        const llama_tokens & tokens, llama_token sampled) {

    // Simple implementation of self-speculative decoding without a draft model.
    //
    const size_t cur_len = tokens.size();

    const size_t n_draft_min = config.size_ngram; // size of n-gram to lookup in token history
    const size_t n_draft_max = config.size_mgram; // the m-gram following the found n-gram is used for draft

    // vector for tokens we want to verify.
    // return empty vector if there is no match.
    llama_tokens draft_tokens;

    // We need at least n_draft_min + n_draft_max + 1 tokens.
    if (cur_len <= static_cast<size_t>(n_draft_min + n_draft_max + 1)) {
        return draft_tokens;
    }

    // pattern search
    llama_tokens pattern;
    pattern.reserve(n_draft_min);
    for (size_t j = cur_len - n_draft_min + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled); // add the last token to the pattern

    size_t match_pos = 0; // we ignore position 0, position 0 == no match
                          // search backwards, but skip the current match (we are currently there)
    for (size_t j = cur_len - n_draft_min - 1; j > 0; --j) {
        bool match = true;
        for (size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft_tokens;
    }

    const size_t copy_max = std::min(
            n_draft_max,
            cur_len - (match_pos + n_draft_min)
            );
    if (copy_max < std::min(n_draft_min,n_draft_max)) {
        return draft_tokens;
    }
    LOG_DBG("%s: #tokens = %zu: found matching pattern at pos %zu, length %zu, draft length %zu\n",
            __func__, cur_len,
            match_pos, pattern.size(), copy_max);

    draft_tokens.reserve(copy_max);
    for (size_t j = 0; j < copy_max; ++j) {
        draft_tokens.push_back(tokens[match_pos + n_draft_min + j]);
    }
    return draft_tokens;
}


using namespace std;
using Clock=chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
static void require(bool pass,const string&msg){if(!pass)throw runtime_error(msg);}
using ctx_ptr=unique_ptr<llama_context,decltype(&llama_free)>;
static string env(const char *key,string fallback){const char *p=getenv(key);return p?p:fallback;}
static void trim(llama_context *c,int pos){
    if(c && llama_memory_seq_pos_max(llama_get_memory(c),0)>=pos)
        require(llama_memory_seq_rm(llama_get_memory(c),0,pos,-1),"partial rollback failed");
}
static int run(int argc,char **argv){
    require(argc>=5&&argc<=7,"spec_probe MODEL short.tsv OUT.jsonl none,mtp,sam,hybrid,adaptive,long48,mtp1,conf1,conf3,ngram,ngfix,ng33,workspace [tokens=32] [threads=4]");
    int cap=argc>5?stoi(argv[5]):32,threads=argc>6?stoi(argv[6]):4;
    require(cap>0&&cap<=512&&threads>0&&threads<=32,"bad token/thread budget");
    int mmax=stoi(env("SPEC_MTP_MAX","3")),smax=stoi(env("SPEC_SAM_MAX","8"));
    require(mmax>0&&mmax<=8 && smax>0&&smax<=8,"bad speculation width");
    string kv=env("SPEC_DRAFT_KV","f16");
    require(kv=="f16"||kv=="q4_0","bad draft KV");
    vector<string> modes;string row;
    istringstream items(argv[4]);bool anymtp=false;
    while(getline(items,row,',')){
        require(row=="none"||row=="mtp"||row=="sam"||row=="adaptive"||row=="hybrid"||row=="ngram"||row=="ngfix"||row=="ng33"||
                row=="long48"||row=="mtp1"||row=="conf1"||row=="conf3"||row=="workspace","bad mode");
        anymtp|=row=="mtp"||row=="adaptive"||row=="hybrid"||row=="long48"||row=="mtp1"||row=="conf1"||row=="conf3";modes.push_back(row);
    }
    ifstream input(argv[2]);vector<pair<string,string>>cases;
    while(getline(input,row)){
        auto tab=row.find('\t');
        require(tab!=string::npos&&tab>0&&row.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == tab,"bad label");
        string text=row.substr(tab+1);
        for(size_t i=0;(i=text.find("\\n",i))!=string::npos;i++)text.replace(i,2,"\n");
        cases.emplace_back(row.substr(0,tab),text);
    }
    require(!modes.empty()&&!cases.empty()&&!ifstream(argv[3]).good(),"no requests or file exists");
    ofstream out;out.exceptions(ios::badbit|ios::failbit);out.open(argv[3]);out<<setprecision(10);
    llama_backend_init();ggml_backend_load_all();
    auto start=Clock::now();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=anymtp;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    auto *m=model.get();require(m,"load failure");
    const double load=elapsed(start);
    auto *v=llama_model_get_vocab(m);int V=llama_vocab_n_tokens(v);
    require(!anymtp || llama_model_n_layer_nextn(m)>0,"no MTP tensors");
    int arm=0;
    for(auto mode:modes){
        bool long48=mode=="long48", width1=long48||mode=="mtp1"||mode=="conf1";
        bool ng=mode=="ngram"||mode=="ngfix"||mode=="ng33";
        bool mtp=mode=="mtp"||mode=="hybrid"||mode=="adaptive"||width1||mode=="conf3";
        bool sam=mode=="sam"||mode=="hybrid"||long48||mode=="workspace";
        common_params_speculative sp;
        sp.types.clear();
        if(sam) sp.types.push_back(COMMON_SPECULATIVE_TYPE_KETTLE_SAM);
        if(mtp) sp.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        sp.draft.n_max=width1?1:mmax;
        sp.draft.p_min=(long48||mode=="conf1"||mode=="conf3")?0.75f:0.0f;sp.draft.adaptive=mode=="adaptive";
        sp.draft.n_gpu_layers=0;sp.draft.ctx_paired=true;
        sp.draft.cache_type_k=sp.draft.cache_type_v=kv=="q4_0"?GGML_TYPE_Q4_0:GGML_TYPE_F16;
        sp.kettle_sam.n_max=mode=="hybrid"?min(mmax,smax):smax;
        if(long48)sp.kettle_sam.min_match=48;
        if(mode=="workspace"){
            sp.kettle_sam.workspace=env("SPEC_WORKSPACE","");
            require(!sp.kettle_sam.workspace.empty(),"supply SPEC_WORKSPACE pointing to the synthetic fixture");
        }
        sp.kettle_sam.adaptive=true;sp.kettle_sam.snap_mod4=mode=="sam"||mode=="workspace";
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=threads;
        cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        // ngram-simple and a SAM wider than MTP both require extra recurrent rollback slots.
        cp.n_rs_seq=max(sp.need_n_rs_seq(),uint32_t(ng?3:(sam?sp.kettle_sam.n_max:0)));
        const uint32_t rollback=cp.n_rs_seq;
        ctx_ptr target(llama_init_from_model(m,cp),llama_free),drafter(nullptr,llama_free);
        auto *t=target.get();require(t,"target init");
        if(mtp){
            cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;cp.ctx_other=t;cp.n_rs_seq=0;
            cp.type_k=cp.type_v=sp.draft.cache_type_k;
            drafter.reset(llama_init_from_model(m,cp));require(bool(drafter),"draft init");
        }
        auto *d=drafter.get();sp.draft.ctx_tgt=t;sp.draft.ctx_dft=d;
        if(mtp||sam||ng) require(llama_n_rs_seq(t)>=rollback,"insufficient recurrent rollback");
        for(auto &item:cases){
            llama_memory_clear(llama_get_memory(t),true);
            if(d)llama_memory_clear(llama_get_memory(d),true);
            common_speculative_ptr spec;
            if(mtp||sam){
                spec.reset(common_speculative_init(sp,1));require(bool(spec),"spec init");
                common_speculative_set_model_info(spec.get(),m);
            }
            auto prompt=common_tokenize(t,item.second,true,false);
            require(prompt.size()>=2&&prompt.size()<=256,"prompt length invalid");
            auto last=prompt.back();prompt.pop_back();
            int orig=prompt.size()+1;
            common_batch batch(t);
            for(int i=0;i<orig-1;i++)batch.add(prompt[i],i,0,false);
            auto begin=Clock::now();
            require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"prefill fail");
            llama_synchronize(t);
            require(common_speculative_process(spec.get(),batch),"draft prefill fail");
            common_speculative_begin(spec.get(),0,prompt);
            if(d)llama_synchronize(d);
            double pre=elapsed(begin);
            vector<int> tokens;
            int proposed=0,accepted=0,steps=0;bool eog=false;
            double draft_s=0,verify_s=0;
            vector<int> rival,blocks,first_draft;
            vector<float> margin;
            begin=Clock::now();
            while(int(tokens.size())<cap&&!eog){
                int past=prompt.size(), budget=cap-int(tokens.size())-1;
                llama_tokens draft;
                auto tick=Clock::now();
                if(ng && budget>0){
                    common_ngram_simple_config cfg={uint16_t(mode=="ng33"?3:4),3};
                    draft=(mode=="ngfix"?probe_simple_fixed:probe_simple_stock)(cfg,prompt,last);
                    if(int(draft.size())>budget)draft.resize(budget);
                }
                if(spec&&budget>0){
                    auto &dp=common_speculative_get_draft_params(spec.get(),0);
                    dp={};dp.drafting=true;dp.n_max=budget;dp.pos0=past;dp.id_last=last;dp.prompt=&prompt;dp.result=&draft;dp.temp=0;
                    common_speculative_draft(spec.get());
                    trim(d,past);
                }
                draft_s+=elapsed(tick);
                require(int(draft.size())<=budget && draft.size()<=llama_n_rs_seq(t),"excess draft");
                batch.clear();batch.add(last,past,0,true);
                for(size_t j=0;j<draft.size();j++)batch.add(draft[j],past+1+j,0,true);
                tick=Clock::now();
                require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"target verify fail");
                llama_synchronize(t);double dt=elapsed(tick);verify_s+=dt;
                require(common_speculative_process(spec.get(),batch),"draft catchup fail");
                size_t a=0;
                blocks.push_back(draft.size()+1);
                first_draft.push_back(draft.empty()?-1:draft.front());
                for(;;){
                    auto *p=llama_get_logits_ith(t,a);require(p,"missing logits");
                    int tok=max_element(p,p+V)-p;require(isfinite(p[tok]),"nonfinite top logit");
                    int runner=tok?0:1;
                    for(int i=0;i<V;i++) if(i!=tok&&p[i]>p[runner]) runner=i;
                    rival.push_back(runner);
                    margin.push_back(isfinite(p[runner])?p[tok]-p[runner]:-1);
                    tokens.push_back(tok);prompt.push_back(last);last=tok;eog=llama_vocab_is_eog(v,tok);
                    if(eog||a==draft.size()||draft[a]!=tok)break;
                    ++a;
                }
                if(spec){
                    common_speculative_report_step_timing(spec.get(),0,1+draft.size(),int64_t(dt*1e6));
                    common_speculative_accept(spec.get(),0,a);
                }
                proposed+=draft.size();accepted+=a;steps++;
                trim(t,prompt.size());trim(d,prompt.size());
            }
            if(d)llama_synchronize(d);
            double seconds=elapsed(begin);
            require(int(tokens.size())==accepted+steps,"counter mismatch");
            out<<"{\"arm\":"<<arm<<",\"mode\":\""<<mode<<"\",\"case\":\""<<item.first<<"\",\"threads\":"<<threads
               <<",\"head\":"<<(env("KETTLE_TWOSTAGE_HEAD","0")=="1")<<",\"draft_kv\":\""<<kv<<"\",\"mtp_max\":"<<sp.draft.n_max
               <<",\"sam_max\":"<<sp.kettle_sam.n_max<<",\"load_s\":"<<load<<",\"prompt_n\":"<<orig<<",\"prefill_s\":"<<pre
               <<",\"gen_n\":"<<tokens.size()<<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds
               <<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted<<",\"steps\":"<<steps
               <<",\"draft_s\":"<<draft_s<<",\"target_s\":"<<verify_s<<",\"eog\":"<<eog<<",\"tokens\":[";
            for(size_t j=0;j<tokens.size();j++)out<<(j?",":"")<<tokens[j];
            auto extra=[&](const char *key,const auto&values){
                    out<<"],\""<<key<<"\":[";
                    for(size_t j=0;j<values.size();j++) out<<(j?",":"")<<values[j];
                };
                extra("rival",rival);extra("margin",margin);extra("blocks",blocks);extra("first_draft",first_draft);
                out<<"],\"rollback\":"<<rollback<<",\"mtp_p_min\":"<<sp.draft.p_min
                   <<",\"sam_min_match\":"<<sp.kettle_sam.min_match<<"}"<<endl;
        }
        arm++;
    }
    return 0;
}
int main(int argc,char **argv){
    try{int ret=run(argc,argv);llama_backend_free();return ret;}
    catch(const exception &e){cerr<<"spec_probe: "<<e.what()<<"\n";return 1;}
}
