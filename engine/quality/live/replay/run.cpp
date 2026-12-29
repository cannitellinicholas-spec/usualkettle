// Single-sequence CPU-only greedy replay. Follows examples/speculative-simple
// using the common server draft chain and partial rollback on recurrent state.
#include "llama.h"
#include "common.h"
#include "intercept.h"
#include <map>
#include <set>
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
    require(argc>=5&&argc<=7,"route_probe MODEL short.tsv OUT.jsonl mtp-control,mtp-window,mtp-cover,mtp-mass,mtp-relax [tokens=32] [threads=4]");
    int cap=argc>5?stoi(argv[5]):32,threads=argc>6?stoi(argv[6]):4;
    require(cap>0&&cap<=512&&threads>0&&threads<=32,"bad token/thread budget");
    int mmax=stoi(env("SPEC_MTP_MAX","3")),smax=stoi(env("SPEC_SAM_MAX","8"));
    require(mmax>0&&mmax<=8 && smax>0&&smax<=8,"bad speculation width");
    string kv=env("SPEC_DRAFT_KV","f16");
    require(kv=="f16"||kv=="q4_0","bad draft KV");
    require(env("KETTLE_TWOSTAGE_HEAD","0")=="0","run with exact logits, KETTLE_TWOSTAGE_HEAD=0");
    setenv("KETTLE_TWOSTAGE_HEAD","0",1);
    using P=gates::Policy;
    const map<string,P> policies{{"control",P::control},{"window",P::window},{"cover",P::cover},{"mass",P::mass},{"relax",P::relax}};
    vector<string> modes;string row;
    istringstream items(argv[4]);bool anymtp=false;
    set<string> used;
    while(getline(items,row,',')){
        require(row.size()>4&& (row.substr(0,4)=="mtp-"||row.substr(0,4)=="sam-")&&policies.count(row.substr(4))&&used.insert(row).second,"bad or duplicate mode");
        anymtp|=row.substr(0,4)=="mtp-";modes.push_back(row);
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
    auto metadata=[&](const string &key){
        char buf[128]; int n=llama_model_meta_val_str(m,key.c_str(),buf,sizeof(buf));
        require(n>0&&n<int(sizeof(buf)),"missing "+key);
        return string(buf);
    };
    const auto arch=metadata("general.architecture");
    const int layers=llama_model_n_layer(m);
    require(layers==40 && stoi(metadata(arch+".expert_count"))==gates::E &&
            stoi(metadata(arch+".expert_used_count"))==gates::K,"requires M06 KAT-Coder 40x256x8");
    int arm=0;
    for(auto mode:modes){
        bool mtp=mode.substr(0,4)=="mtp-",sam=!mtp;
        Intercept hook;
        hook.policy=policies.at(mode.substr(4));
        common_params_speculative sp;
        sp.types.clear();
        if(sam) sp.types.push_back(COMMON_SPECULATIVE_TYPE_KETTLE_SAM);
        if(mtp) sp.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        sp.draft.n_max=mmax;sp.draft.adaptive=false;
        sp.draft.n_gpu_layers=0;sp.draft.ctx_paired=true;
        sp.draft.cache_type_k=sp.draft.cache_type_v=kv=="q4_0"?GGML_TYPE_Q4_0:GGML_TYPE_F16;
        sp.kettle_sam.n_max=smax;
        sp.kettle_sam.adaptive=true;sp.kettle_sam.snap_mod4=sam;
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=threads;
        cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_rs_seq=sp.need_n_rs_seq();
        cp.cb_eval=Intercept::eval;cp.cb_eval_user_data=&hook;
        ctx_ptr target(llama_init_from_model(m,cp),llama_free),drafter(nullptr,llama_free);
        auto *t=target.get();require(t,"target init");
        if(mtp){
            cp.cb_eval=nullptr;cp.cb_eval_user_data=nullptr;
            cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;cp.ctx_other=t;cp.n_rs_seq=0;
            cp.type_k=cp.type_v=sp.draft.cache_type_k;
            drafter.reset(llama_init_from_model(m,cp));require(bool(drafter),"draft init");
        }
        auto *d=drafter.get();sp.draft.ctx_tgt=t;sp.draft.ctx_dft=d;
        if(mtp||sam) require(llama_n_rs_seq(t)>=sp.need_n_rs_seq(),"insufficient recurrent rollback");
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
            hook.stats={};
            int relaxed=0, mismatches=0;
            vector<int> tokens;
            int proposed=0,accepted=0,steps=0;bool eog=false;
            double draft_s=0,verify_s=0;
            begin=Clock::now();
            while(int(tokens.size())<cap&&!eog){
                int past=prompt.size(), budget=cap-int(tokens.size())-1;
                llama_tokens draft;
                auto tick=Clock::now();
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
                hook.start(int(draft.size())+1);
                tick=Clock::now();
                require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"target verify fail");
                llama_synchronize(t);hook.finish(layers);double dt=elapsed(tick);verify_s+=dt;
                require(common_speculative_process(spec.get(),batch),"draft catchup fail");
                size_t a=0;
                for(;;){
                    auto *p=llama_get_logits_ith(t,a);require(p,"missing logits");
                    int tok=max_element(p,p+V)-p;require(isfinite(p[tok]),"nonfinite top logit");
                    if(a<draft.size()&&tok!=draft[a]){
                        ++mismatches;
                        const int candidate=draft[a];
                        require(candidate>=0&&candidate<V,"bad draft token");
                        // UK-094. Diagnostic only. Neither side may cross an EOG boundary.
                        if(hook.policy==P::relax && !llama_vocab_is_eog(v,tok) &&
                           !llama_vocab_is_eog(v,candidate) && gates::near_miss(p[tok],p[candidate])) {
                            tok=candidate; ++relaxed;
                        }
                    }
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
            const auto &s=hook.stats;
            require(s.layers==steps*layers && s.slots==layers*gates::K*(steps+proposed),"router coverage mismatch");
            out<<"{\"arm\":"<<arm<<",\"mode\":\""<<mode<<"\",\"case\":\""<<item.first<<"\",\"threads\":"<<threads
               <<",\"head\":"<<(env("KETTLE_TWOSTAGE_HEAD","0")=="1")<<",\"draft_kv\":\""<<kv<<"\",\"mtp_max\":"<<mmax
               <<",\"sam_max\":"<<sp.kettle_sam.n_max<<",\"load_s\":"<<load<<",\"prompt_n\":"<<orig<<",\"prefill_s\":"<<pre
               <<",\"gen_n\":"<<tokens.size()<<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds
               <<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted<<",\"steps\":"<<steps
               <<",\"router_layers\":"<<s.layers<<",\"wide_layers\":"<<s.wide_layers<<",\"slots\":"<<s.slots
               <<",\"skipped\":"<<s.skipped<<",\"before_union\":"<<s.before_union<<",\"after_union\":"<<s.after_union
               <<",\"mean_lost_mass\":"<<s.mass_lost*gates::K/s.slots<<",\"min_retained\":"<<s.min_fraction
               <<",\"mismatches\":"<<mismatches<<",\"relaxed\":"<<relaxed
               <<",\"draft_s\":"<<draft_s<<",\"target_s\":"<<verify_s<<",\"eog\":"<<eog<<",\"tokens\":[";
            for(size_t j=0;j<tokens.size();j++)out<<(j?",":"")<<tokens[j];
            out<<"]}"<<endl;
        }
        arm++;
    }
    return 0;
}
int main(int argc,char **argv){
    try{int ret=run(argc,argv);llama_backend_free();return ret;}
    catch(const exception &e){cerr<<"route_probe: "<<e.what()<<"\n";return 1;}
}
