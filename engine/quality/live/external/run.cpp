// UK-100 and UK-084. One immutable target and a separate Qwen CPU drafter.
// Sequence 0 holds committed draft state and sequence 1 is a scratch branch.
// The target alone decides every emitted token.
#include "llama.h"
#include "common.h"
#include "speculative.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
using namespace std;
using Clock=chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
static void require(bool pass,const string&msg){if(!pass)throw runtime_error(msg);}
using ctx_ptr=unique_ptr<llama_context,decltype(&llama_free)>;
using mdl_ptr=unique_ptr<llama_model,decltype(&llama_model_free)>;
static int argmax(llama_context*c,int i,int V){
    auto *p=llama_get_logits_ith(c,i);require(p,"missing logits");
    int tok=max_element(p,p+V)-p;
    require(isfinite(p[tok]),"invalid logit");return tok;
}
static void propose(common_speculative *spec,int seq,llama_tokens &prompt,int last,llama_tokens &dest,int limit){
    auto &dp=common_speculative_get_draft_params(spec,seq);
    dp={};dp.drafting=true;dp.n_max=limit;dp.pos0=prompt.size();dp.id_last=last;
    dp.prompt=&prompt;dp.result=&dest;dp.temp=0;
    common_speculative_draft(spec);
    require(int(dest.size())<=limit,"excess candidates");
}
struct Tokens {
    int text_mismatch=0,special_mismatch=0;
    bool native=false;
    vector<bool> valid;
    Tokens(llama_model *a,llama_model *b) {
        auto *v=llama_model_get_vocab(a),*d=llama_model_get_vocab(b);
        const int n=llama_vocab_n_tokens(v),m=llama_vocab_n_tokens(d);
        require(n==248320&&m>0&&llama_vocab_type(v)==llama_vocab_type(d),"target/draft vocabulary types");
        valid.assign(max(n,m),false);
        for(int i=0;i<int(valid.size());i++) {
            if(i>=n||i>=m||strcmp(llama_vocab_get_text(v,i),llama_vocab_get_text(d,i))) {
                ++text_mismatch;continue;
            }
            if(llama_vocab_is_control(v,i)!=llama_vocab_is_control(d,i)||
                llama_vocab_is_eog(v,i)!=llama_vocab_is_eog(d,i)) {
                ++special_mismatch;continue;
            }
            valid[i]=true;
        }
        native=common_speculative_are_compatible(a,b)&&text_mismatch==0;
        cerr<<"vocab target="<<n<<" draft="<<m<<" id_text_differences="<<text_mismatch
            <<" special_differences="<<special_mismatch<<" draft_simple="<<native<<endl;
        require(text_mismatch<4096,"too many vocabulary differences");
    }
};
static void run(int argc,char**argv){
    require(argc==7,"external_probe KAT QWEN cases.tsv NEW.jsonl cap threads");
    const int cap=stoi(argv[5]),threads=stoi(argv[6]),W=3;
    require(cap>1&&cap<=256&&threads>0&&threads<=12,"bad limits");
    setenv("KETTLE_TWOSTAGE_HEAD","0",1);
    vector<pair<string,string>> cases;string row;
    ifstream input(argv[3]);
    while(getline(input,row)){
        auto tab=row.find('\t');
        require(tab!=string::npos&&tab>0&&row.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-")==tab,"bad label");
        string text=row.substr(tab+1);
        for(size_t i=0;(i=text.find("\\n",i))!=string::npos;i++)text.replace(i,2,"\n");
        cases.emplace_back(row.substr(0,tab),text);
    }
    require(!cases.empty()&&!ifstream(argv[4]).good(),"missing prompts or output exists");
    ofstream out(argv[4]);out.exceptions(ios::badbit|ios::failbit);out<<setprecision(10);
    llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=false;
    mdl_ptr target_model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    mdl_ptr draft_model(llama_model_load_from_file(argv[2],mp),llama_model_free);
    auto *m=target_model.get(), *q=draft_model.get();
    require(m&&q&&llama_model_n_layer(m)==40&&llama_model_n_embd(q)<llama_model_n_embd(m),"KAT and compact Qwen load");
    Tokens voc(m,q);
    auto *v=llama_model_get_vocab(m);
    const int V=llama_vocab_n_tokens(v),D=llama_vocab_n_tokens(llama_model_get_vocab(q));
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq=W;
    ctx_ptr target(llama_init_from_model(m,cp),llama_free);
    auto *t=target.get();require(t&&int(llama_n_rs_seq(t))>=W,"target rollback");
    cp.n_seq_max=2;cp.kv_unified=true;cp.n_rs_seq=0;cp.type_k=cp.type_v=GGML_TYPE_F16;
    ctx_ptr secondary(llama_init_from_model(q,cp),llama_free);
    auto *d=secondary.get();require(d,"secondary Qwen context");
    auto *mem=llama_get_memory(d);
    for(string mode:{"none","external","tiered","tiered_gate"}) for(auto &item:cases){
        const bool external=mode!="none", tier=mode=="tiered"||mode=="tiered_gate";
        auto prompt=common_tokenize(t,item.second,true,false);
        require(prompt.size()>1&&prompt.size()<=256,"prompt length");
        require(prompt==common_tokenize(d,item.second,true,false),"tokenizer disagreement on test input");
        for(auto id:prompt)require(voc.valid.at(id),"prompt contains mismatched token");
        int last=prompt.back();prompt.pop_back();
        llama_memory_clear(llama_get_memory(t),true);llama_memory_clear(mem,true);
        common_speculative_ptr simple,sam;
        if(external&&voc.native){
            common_params_speculative sp;
            sp.types={COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
            sp.draft.n_gpu_layers=0;sp.draft.n_max=W;sp.draft.n_min=1;sp.draft.p_min=0;
            sp.draft.ctx_tgt=t;sp.draft.ctx_dft=d;sp.draft.backend_sampling=false;
            simple.reset(common_speculative_init(sp,2));require(bool(simple),"draft-simple init");
            common_speculative_set_model_info(simple.get(),m);
            common_speculative_begin(simple.get(),1,prompt);
        }
        if(tier) {
            common_params_speculative sp;
            sp.types={COMMON_SPECULATIVE_TYPE_KETTLE_SAM};
            sp.kettle_sam.n_max=W;sp.kettle_sam.adaptive=false;sp.kettle_sam.snap_mod4=false;
            sp.draft.ctx_tgt=t;
            sam.reset(common_speculative_init(sp,1));require(bool(sam),"SAM init");
            common_speculative_set_model_info(sam.get(),m);
        }
        common_batch b(t),db(d);
        int synced=0,sync_batches=0,sync_tokens=0,deferred=0;
        auto sync_prefix=[&](){
            while(synced<int(prompt.size())){
                db.clear();int stop=min(synced+256,int(prompt.size()));
                for(int i=synced;i<stop;i++){
                    require(voc.valid.at(prompt[i]),"cannot transfer mismatched token");
                    db.add(prompt[i],i,0,false);
                }
                require(!llama_process(d,LLAMA_PROCESS_TYPE_DECODE,db.get()),"Qwen sync");llama_synchronize(d);
                ++sync_batches;sync_tokens+=stop-synced;synced=stop;
            }
            require(llama_memory_seq_pos_max(mem,0)==synced-1,"committed prefix length");
        };
        auto begin=Clock::now();
        for(int i=0;i<int(prompt.size());i++)b.add(prompt[i],i,0,false);
        require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,b.get()),"prefill");llama_synchronize(t);
        if(external&&!tier)sync_prefix();
        if(tier){
            require(common_speculative_process(sam.get(),b),"SAM prefill");
            common_speculative_begin(sam.get(),0,prompt);
        }
        unordered_map<int,int> next;
        if(tier)for(size_t j=1;j<prompt.size();j++)next[prompt[j-1]]=prompt[j];
        double pre=elapsed(begin),ds=0,ts=0;
        vector<int> tokens;
        int steps=0,proposed=0,accepted=0,rollbacks=0,saved=0,bad=0,chances=0,skips=0;
        array<int,4> tries{},counts{},hits{};
        bool eog=false;
        begin=Clock::now();
        while(int(tokens.size())<cap&&!eog){
            int past=int(prompt.size()),budget=min(W,cap-int(tokens.size())-1);
            llama_tokens guesses;
            int source=0;
            auto tick=Clock::now();
            if(tier&&budget>0){
                propose(sam.get(),0,prompt,last,guesses,budget);
                if(!guesses.empty())source=1;
                else {
                    int token=last;
                    for(int j=0;j<budget;j++){
                        auto it=next.find(token);if(it==next.end())break;
                        token=it->second;guesses.push_back(token);
                        if(llama_vocab_is_eog(v,token))break;
                    }
                    if(!guesses.empty())source=2;
                }
            }
            if(external&&!source&&budget>0){
                bool launch=true;
                if(mode=="tiered_gate"&&counts[3]>=6&&double(hits[3])/counts[3]<.44)
                    launch=(chances%32)<2;
                ++chances;
                if(!launch)++skips;
                if(launch){
                    source=3;
                    require(voc.valid.at(last),"cannot transfer anchor");
                    sync_prefix();
                    llama_memory_seq_cp(mem,0,1,0,-1);
                    require(llama_memory_seq_pos_max(mem,1)==past-1,"scratch fork failed");
                    if(simple)propose(simple.get(),1,prompt,last,guesses,budget);
                    else {
                        // Fail closed on mismatches; only identical token IDs
                        // may pass between models in compatibility mode.
                        for(int i=0;i<budget;i++){
                            db.clear();db.add(i?guesses.back():last,past+i,1,true);
                            require(!llama_process(d,LLAMA_PROCESS_TYPE_DECODE,db.get()),"compat draft");
                            llama_synchronize(d);
                            auto tok=argmax(d,0,D);guesses.push_back(tok);
                            if(!voc.valid.at(tok)||llama_vocab_is_eog(v,tok))break;
                        }
                    }
                    llama_synchronize(d);
                    require(!guesses.empty(),"no Qwen proposals");
                    auto stop=find_if(guesses.begin(),guesses.end(),[&](int id){return !voc.valid.at(id);});
                    if(stop!=guesses.end()){++bad;guesses.erase(stop,guesses.end());}
                }
            }
            if(tier&&(source==1||source==2))++deferred;
            ds+=elapsed(tick);tick=Clock::now();
            b.clear();b.add(last,past,0,true);
            for(int j=0;j<int(guesses.size());j++)b.add(guesses[j],past+1+j,0,true);
            require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,b.get()),"verify");llama_synchronize(t);
            double dt=elapsed(tick);ts+=dt;
            if(tier)require(common_speculative_process(sam.get(),b),"SAM process");
            size_t a=0;
            for(;;){
                int tok=argmax(t,int(a),V);
                if(tier)next[last]=tok;
                tokens.push_back(tok);prompt.push_back(last);last=tok;eog=llama_vocab_is_eog(v,tok);
                if(eog||a==guesses.size()||guesses[a]!=tok)break;
                ++a;
            }
            ++tries[source];counts[source]+=guesses.size();hits[source]+=a;
            proposed+=guesses.size();accepted+=a;++steps;
            if(source==1){
                common_speculative_report_step_timing(sam.get(),0,1+guesses.size(),int64_t(dt*1e6));
                common_speculative_accept(sam.get(),0,a);
            }
            if(source==3){
                auto s=Clock::now();
                if(simple)common_speculative_accept(simple.get(),1,a);
                int end=llama_memory_seq_pos_max(mem,1)+1;
                // The last guess was sampled and need not be present in KV.
                // A whole-branch commit is safe only up to the verified input.
                if(end==past+int(guesses.size())&&end<=int(prompt.size())){
                    llama_memory_seq_cp(mem,1,0,0,-1);
                    synced=end;++saved;
                }
                require(llama_memory_seq_rm(mem,1,0,-1)&&llama_memory_seq_pos_max(mem,0)==synced-1,"scratch removal");
                ds+=elapsed(s);
            }
            if(llama_memory_seq_pos_max(llama_get_memory(t),0)>=int(prompt.size())){
                require(llama_memory_seq_rm(llama_get_memory(t),0,prompt.size(),-1),"target rollback");++rollbacks;
            }
        }
        const double seconds=elapsed(begin);
        require(int(tokens.size())==steps+accepted,"accounting");
        out<<"{\"case\":\""<<item.first<<"\",\"mode\":\""<<mode<<"\",\"threads\":"<<threads
           <<",\"width\":"<<W<<",\"native_simple\":"<<bool(simple)<<",\"id_mismatch\":"<<voc.text_mismatch
           <<",\"special_mismatch\":"<<voc.special_mismatch<<",\"rejected_unmapped\":"<<bad
           <<",\"sync_batches\":"<<sync_batches<<",\"sync_tokens\":"<<sync_tokens<<",\"deferred\":"<<deferred
           <<",\"target_rollbacks\":"<<rollbacks<<",\"draft_commits\":"<<saved<<",\"skips\":"<<skips
           <<",\"steps\":"<<steps<<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted
           <<",\"prefill_s\":"<<pre<<",\"draft_s\":"<<ds<<",\"target_s\":"<<ts<<",\"gen_n\":"<<tokens.size()
           <<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds<<",\"eog\":"<<eog;
        auto array=[&](const char*name,const auto &xs){
            out<<char(44)<<char(34)<<name<<char(34)<<":[";
            for(size_t j=0;j<xs.size();j++)out<<(j?",":"")<<xs[j];
            out<<"]";
        };
        array("source_steps",tries);array("source_proposed",counts);array("source_accepted",hits);
        array("tokens",tokens);out<<"}"<<endl;
    }
}
int main(int argc,char **argv){
    try{run(argc,argv);llama_backend_free();return 0;}
    catch(const exception &e){cerr<<e.what()<<"\n";return 1;}
}
