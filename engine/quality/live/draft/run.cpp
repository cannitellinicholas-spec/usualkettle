// Single-sequence CPU-only greedy replay. Follows examples/speculative-simple
// using the common server draft chain and partial rollback on recurrent state.
#include "llama.h"
#include "common.h"
#include "projection.h"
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
    require(argc>=5&&argc<=7,"draft_probe MODEL short.tsv OUT.jsonl mtp,d16,d32,q4,adaptive,staged,staged32 [tokens=32] [threads=4]");
    int cap=argc>5?stoi(argv[5]):32,threads=argc>6?stoi(argv[6]):4;
    require(cap>0&&cap<=512&&threads>0&&threads<=32,"bad token/thread budget");
    int mmax=stoi(env("SPEC_MTP_MAX","3")),smax=stoi(env("SPEC_SAM_MAX","8"));
    require(mmax>0&&mmax<=8 && smax>0&&smax<=8,"bad speculation width");
    string kv=env("SPEC_DRAFT_KV","f16");
    require(kv=="f16"||kv=="q4_0","bad draft KV");
    require(env("KETTLE_TWOSTAGE_HEAD","0")=="0","requires KETTLE_TWOSTAGE_HEAD=0");
    setenv("KETTLE_TWOSTAGE_HEAD","0",1);
    const set<string> valid{"none","mtp","plain6","d16","d32","q4","q4x32","adaptive","adaptive32","staged","staged32","utility","utility32"};
    set<string> used;
    vector<string> modes;string row;
    istringstream items(argv[4]);bool anymtp=false;
    while(getline(items,row,',')){
        require(valid.count(row)&&used.insert(row).second,"bad/duplicate mode");
        anymtp|=row!="none";modes.push_back(row);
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
        const bool mtp=mode!="none",sam=mode=="staged"||mode=="staged32";
        const bool q4=mode=="q4"||mode=="q4x32";
        const int rows=mode=="d16"?16384:(mode=="d32"||mode=="q4x32"||mode=="adaptive32"||mode=="staged32"||mode=="utility32"?32768:V);
        require(V==draft::vocab,"requires KAT-Coder full vocabulary");
        draft::Projection head;
        const bool utility=mode=="utility"||mode=="utility32";
        head.measure_confidence=utility;
        auto prep=Clock::now();
        if(rows<V||q4||mode=="plain6") head.prepare(argv[1],rows,q4);
        const double setup=elapsed(prep);
        cerr<<"starting mode="<<mode<<" rows="<<rows<<" added bytes="<<head.bytes<<" setup_s="<<setup<<endl;
        common_params_speculative sp;
        sp.types.clear();
        if(sam) sp.types.push_back(COMMON_SPECULATIVE_TYPE_KETTLE_SAM);
        if(mtp) sp.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        sp.draft.n_max=mmax;sp.draft.adaptive=mode=="adaptive"||mode=="adaptive32";
        sp.draft.backend_sampling=false;
        sp.draft.n_gpu_layers=0;sp.draft.ctx_paired=true;
        sp.draft.cache_type_k=sp.draft.cache_type_v=kv=="q4_0"?GGML_TYPE_Q4_0:GGML_TYPE_F16;
        sp.kettle_sam.n_max=sam&&mtp?min(mmax,smax):smax;
        sp.kettle_sam.adaptive=true;sp.kettle_sam.snap_mod4=false;
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=threads;
        cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_rs_seq=sp.need_n_rs_seq();
        ctx_ptr target(llama_init_from_model(m,cp),llama_free),drafter(nullptr,llama_free);
        auto *t=target.get();require(t,"target init");
        if(mtp){
            cp.cb_eval=draft::Projection::eval;cp.cb_eval_user_data=&head;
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
            head.calls=0;
            Utility ctl;
            if(utility)llama_kettle_reset_moe_rho_hat();
            int fast_steps=0,fast_proposed=0,fast_accepted=0,mtp_steps=0;
            int width[9]={};
            vector<int> tokens;
            int proposed=0,accepted=0,steps=0;bool eog=false;
            double draft_s=0,verify_s=0;
            begin=Clock::now();
            while(int(tokens.size())<cap&&!eog){
                int past=prompt.size(), budget=cap-int(tokens.size())-1;
                llama_tokens draft;
                bool fast=false;
                auto tick=Clock::now();
                if(spec&&budget>0){
                    auto &dp=common_speculative_get_draft_params(spec.get(),0);
                    dp={};dp.drafting=true;dp.n_max=budget;dp.pos0=past;dp.id_last=last;dp.prompt=&prompt;dp.result=&draft;dp.temp=0;
                    head.begin();
                    common_speculative_draft(spec.get());
                    if(d)llama_synchronize(d);
                    head.finish();
                    if(head.steps) {
                        ++mtp_steps;
                        require(head.steps>=int(draft.size())&&head.steps<=mmax,"invalid MTP head count");
                    } else if(!draft.empty()) {
                        require(sam,"MTP proposal without active MTP head");
                        ++fast_steps;
                        fast=true;
                        fast_proposed+=draft.size();
                    }
                    trim(d,past);
                    if(utility)draft.resize(ctl.select(int(draft.size()),head.probability,elapsed(tick)));
                }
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
                if(fast) fast_accepted+=a;
                ++width[draft.size()];
                proposed+=draft.size();accepted+=a;steps++;
                trim(t,prompt.size());trim(d,prompt.size());
            }
            if(d)llama_synchronize(d);
            double seconds=elapsed(begin);
            require(int(tokens.size())==accepted+steps,"counter mismatch");
            if(mtp&&tokens.size()>1&&!sam&&!sp.draft.adaptive)require(head.calls>0,"no draft head callback");
            out<<"{\"arm\":"<<arm<<",\"mode\":\""<<mode<<"\",\"case\":\""<<item.first<<"\",\"threads\":"<<threads
               <<",\"head\":"<<(env("KETTLE_TWOSTAGE_HEAD","0")=="1")<<",\"draft_kv\":\""<<kv<<"\",\"mtp_max\":"<<mmax
               <<",\"sam_max\":"<<sp.kettle_sam.n_max<<",\"load_s\":"<<load<<",\"prompt_n\":"<<orig<<",\"prefill_s\":"<<pre
               <<",\"gen_n\":"<<tokens.size()<<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds
               <<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted<<",\"steps\":"<<steps
               <<",\"mtp_calls\":"<<head.calls<<",\"mtp_steps\":"<<mtp_steps<<",\"sam_steps\":"<<fast_steps
               <<",\"sam_proposed\":"<<fast_proposed<<",\"sam_accepted\":"<<fast_accepted
               <<",\"draft_head_rows\":"<<(mtp?rows:0)<<",\"draft_head_q4\":"<<q4
               <<",\"extra_bytes\":"<<head.bytes<<",\"draft_setup_s\":"<<setup
               <<",\"utility_measured\":"<<ctl.measured<<",\"utility_trimmed\":"<<ctl.trimmed
               <<",\"overlap_samples\":"<<ctl.overlap_samples<<",\"mean_overlap\":"<<ctl.overlap_total/max(1,ctl.overlap_samples)
               <<",\"width_hist\":[";
            for(int k=0;k<=8;k++)out<<(k?",":"")<<width[k];
            out<<"],\"draft_s\":"<<draft_s<<",\"target_s\":"<<verify_s<<",\"eog\":"<<eog<<",\"tokens\":[";
            for(size_t j=0;j<tokens.size();j++)out<<(j?",":"")<<tokens[j];
            out<<"]}"<<endl;
        }
        arm++;
    }
    return 0;
}
int main(int argc,char **argv){
    try{int ret=run(argc,argv);llama_backend_free();return ret;}
    catch(const exception &e){cerr<<"draft_probe: "<<e.what()<<"\n";return 1;}
}
