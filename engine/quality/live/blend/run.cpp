// Single-sequence CPU-only greedy replay. Follows examples/speculative-simple
// using the common server draft chain and partial rollback on recurrent state.
#include "llama.h"
#include "common.h"
#include "../draft/projection.h"
#include <set>
#include "nlohmann/json.hpp"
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
static string env(const string& key,string fallback){const char *p=getenv(key.c_str());return p?p:fallback;}
static void trim(llama_context *c,int pos){
    if(c && llama_memory_seq_pos_max(llama_get_memory(c),0)>=pos)
        require(llama_memory_seq_rm(llama_get_memory(c),0,pos,-1),"partial rollback failed");
}
// M06 exports these C++ hooks in src/llama-ext.h.
LLAMA_API float llama_kettle_get_moe_rho_hat(void);
LLAMA_API void llama_kettle_reset_moe_rho_hat(void);
struct Utility {
    int trials[9]={}, passed[9]={}, seen[9]={};
    double time[9]={}, rho_sum[9]={};
    double last_overlap=0.0;
    int measured=0, trimmed=0, overlap_samples=0;
    double overlap_total=0;
    int select(int available,const double *p,double spent) {
        if(!available)return 0;
        // Pay calibration in full and obtain real T(1)..T(B) on this request.
        for(int i=0;i<=available;i++)if(!trials[i])return i;
        double expected=1,survive=1,best=-1;int take=0;
        for(int i=0;i<=available;i++) {
            if(i) {
                const double success=(passed[i]+2*p[i-1])/(seen[i]+2.);
                survive*=success;
                expected+=survive;
            }
            // Correct measured costs for the change in estimated distinct
            // expert demand. Use lagged overlap only, never future routes.
            const double mean_overlap=rho_sum[i]/trials[i];
            const double factor=(1+i*(1-last_overlap))/(1+i*(1-mean_overlap));
            const double cost=spent+time[i]/trials[i]*(.5+.5*factor);
            const double utility=expected/cost;
            if(utility>best) {best=utility;take=i;}
        }
        ++measured;trimmed+=available-take;
        return take;
    }
    void observe(int n,int a,double dt,float rho) {
        ++trials[n];time[n]+=dt;
        if(n>0&&rho>=0&&rho<=1) {
            last_overlap=rho;overlap_total+=rho;++overlap_samples;
        }
        rho_sum[n]+=last_overlap;
        for(int i=1;i<=n&&i<=a+1;i++){++seen[i];passed[i]+=i<=a;}
    }
};
static int run(int argc,char **argv){
    require(argc==5,"blend_probe MODEL live/cases.tsv OUT.jsonl mtp,d32,adaptive32,utility");
    const int mmax=3,smax=8,maxcap=48,nt=6;
    const string cache="qq",kv="f16";
    require(env("KETTLE_TWOSTAGE_HEAD","")=="1"&&env("KETTLE_TWOSTAGE_HEAD_HOT_ROWS","")=="32768"&&
            env("KETTLE_TWOSTAGE_HEAD_STATS","")=="1"&&env("KETTLE_UK062_BP","")=="1","missing head or R8 settings");
    vector<string> modes;string row;
    istringstream items(argv[4]);
    set<string> present;
    while(getline(items,row,',')){
        require(row=="mtp"||row=="d32"||row=="adaptive32"||row=="utility","bad mode");
        present.insert(row);modes.push_back(row);
    }
    require(present.count("mtp")&&present.size()>=2,"need stock and candidate");
    set<string> names;
    ifstream input(argv[2]);vector<pair<string,string>>cases;
    while(getline(input,row)){
        auto tab=row.find('\t');
        require(tab!=string::npos&&tab>0&&row.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == tab,"bad label");
        string text=row.substr(tab+1);
        for(size_t i=0;(i=text.find("\\n",i))!=string::npos;i++)text.replace(i,2,"\n");
        require(names.insert(row.substr(0,tab)).second,"duplicate prompt");
        cases.emplace_back(row.substr(0,tab),text);
    }
    require(cases.size()==8&&!ifstream(argv[3]).good(),"no requests or file exists");
    ofstream out;out.exceptions(ios::badbit|ios::failbit);out.open(argv[3]);out<<setprecision(10);
    llama_backend_init();ggml_backend_load_all();
    auto start=Clock::now();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=true;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    auto *m=model.get();require(m,"load failure");
    const double load=elapsed(start);
    auto *v=llama_model_get_vocab(m);int V=llama_vocab_n_tokens(v);
    require(llama_model_n_layer_nextn(m)>0&&V==draft::vocab,"no MTP tensors");
    int arm=0;
    for(auto mode:modes){
        const bool compact=mode=="d32"||mode=="adaptive32",adaptive=mode=="adaptive32",utility=mode=="utility";
        auto setup_start=Clock::now();
        draft::Projection projection;
        projection.measure_confidence=utility;
        if(compact)projection.prepare(argv[1],32768,false);
        require(projection.bytes==(compact?55050240:0),"draft head matrix size");
        double setup=elapsed(setup_start);
        common_params_speculative sp;
        sp.types={COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        sp.draft.n_max=mmax;sp.draft.adaptive=adaptive;
        sp.draft.n_gpu_layers=0;sp.draft.ctx_paired=true;
        sp.draft.backend_sampling=true;
        sp.draft.cache_type_k=sp.draft.cache_type_v=GGML_TYPE_F16;
        sp.kettle_sam.n_max=smax;
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads_batch=7;cp.n_threads=nt;
        cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_rs_seq=sp.need_n_rs_seq();
        require(cp.n_rs_seq>=3,"rollback depth");
        ctx_ptr target(llama_init_from_model(m,cp),llama_free),drafter(nullptr,llama_free);
        auto *t=target.get();require(t,"target init");
        cp.cb_eval=draft::Projection::eval;cp.cb_eval_user_data=&projection;
        cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;cp.ctx_other=t;cp.n_rs_seq=0;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        drafter.reset(llama_init_from_model(m,cp));require(bool(drafter),"draft init");
        auto *d=drafter.get();sp.draft.ctx_tgt=t;sp.draft.ctx_dft=d;
        require(llama_n_rs_seq(t)>=sp.need_n_rs_seq(),"insufficient recurrent rollback");
        cerr<<"blend arm "<<arm<<" "<<mode<<endl;
        for(auto &item:cases){
            int cap=maxcap;
            llama_memory_clear(llama_get_memory(t),true);
            if(d)llama_memory_clear(llama_get_memory(d),true);
            common_speculative_ptr spec;
            {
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
            projection.calls=0;
            Utility ctl;
            int before_trim=0;
            if(utility)llama_kettle_reset_moe_rho_hat();
            int widths[4]={};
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
                    projection.begin();
                    common_speculative_draft(spec.get());
                    llama_synchronize(d);
                    projection.finish();
                    require(projection.steps>=int(draft.size())&&projection.steps<=3,"unexpected MTP calls");
                    trim(d,past);
                    before_trim+=draft.size();
                    if(utility)draft.resize(ctl.select(int(draft.size()),projection.probability,elapsed(tick)));
                }
                require(draft.size()<=3,"proposal width");
                for(auto x:draft) require(x>=0&&x<V&&(!compact||binary_search(projection.order.begin(),projection.order.end(),x)),
                                         "proposal outside draft matrix");
                ++widths[draft.size()];
                draft_s+=elapsed(tick);
                require(int(draft.size())<=budget && draft.size()<=llama_n_rs_seq(t),"excess draft");
                batch.clear();batch.add(last,past,0,true);
                for(size_t j=0;j<draft.size();j++)batch.add(draft[j],past+1+j,0,true);
                tick=Clock::now();
                require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"target verify fail");
                llama_synchronize(t);double dt=elapsed(tick);verify_s+=dt;
                float overlap=utility?llama_kettle_get_moe_rho_hat():-1;
                require(common_speculative_process(spec.get(),batch),"draft catchup fail");
                size_t a=0;
                for(;;){
                    auto *p=llama_get_logits_ith(t,a);require(p,"missing logits");
                    int tok=max_element(p,p+V)-p;require(isfinite(p[tok]),"nonfinite top logit");
                    tokens.push_back(tok);prompt.push_back(last);last=tok;eog=llama_vocab_is_eog(v,tok);
                    if(eog||a==draft.size()||draft[a]!=tok)break;
                    ++a;
                }
                if(spec){
                    common_speculative_report_step_timing(spec.get(),0,1+draft.size(),int64_t(dt*1e6));
                    common_speculative_accept(spec.get(),0,a);
                }
                if(utility)ctl.observe(int(draft.size()),int(a),dt,overlap);
                proposed+=draft.size();accepted+=a;steps++;
                trim(t,prompt.size());trim(d,prompt.size());
            }
            if(d)llama_synchronize(d);
            double seconds=elapsed(begin);
            require(int(tokens.size())==accepted+steps,"counter mismatch");
            require(int(tokens.size())==steps+accepted&&projection.calls>=proposed&&projection.calls>0&&proposed>0,
                    "inactive proposal or missing draft projection");
            out<<"{\"arm\":"<<arm<<",\"mode\":\""<<mode<<"\",\"case\":\""<<item.first<<"\",\"threads\":"<<nt<<",\"cache\":\""<<cache<<"\""
               <<",\"head\":"<<(env("KETTLE_TWOSTAGE_HEAD","0")=="1")<<",\"draft_kv\":\""<<kv<<"\",\"mtp_max\":"<<mmax
               <<",\"sam_max\":"<<sp.kettle_sam.n_max<<",\"load_s\":"<<load<<",\"prompt_n\":"<<orig<<",\"prefill_s\":"<<pre
               <<",\"gen_n\":"<<tokens.size()<<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds
               <<",\"before_trim\":"<<before_trim<<",\"utility_measured\":"<<ctl.measured<<",\"utility_trimmed\":"<<ctl.trimmed
               <<",\"overlap_samples\":"<<ctl.overlap_samples<<",\"mean_overlap\":"<<ctl.overlap_total/max(1,ctl.overlap_samples)
               <<",\"batch_threads\":7,\"backend_sampling\":1,\"r8\":1,\"draft_head_rows\":"<<(compact?32768:V)
               <<",\"draft_setup_s\":"<<setup<<",\"extra_bytes\":"<<projection.bytes<<",\"mtp_calls\":"<<projection.calls
               <<",\"width_hist\":["<<widths[0]<<","<<widths[1]<<","<<widths[2]<<","<<widths[3]<<"]"
               <<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted<<",\"steps\":"<<steps
               <<",\"draft_s\":"<<draft_s<<",\"target_s\":"<<verify_s<<",\"eog\":"<<eog<<",\"tokens\":[";
            for(size_t j=0;j<tokens.size();j++)out<<(j?",":"")<<tokens[j];
            string body;for(int tok:tokens)body+=common_token_to_piece(t,tok,false);
            out<<"],\"text\":"<<nlohmann::json(body).dump(-1,' ',false,nlohmann::json::error_handler_t::replace)<<"}"<<endl;
        }
        arm++;
    }
    return 0;
}
int main(int argc,char **argv){
    try{int ret=run(argc,argv);llama_backend_free();return ret;}
    catch(const exception &e){cerr<<"blend_probe: "<<e.what()<<"\n";return 1;}
}
