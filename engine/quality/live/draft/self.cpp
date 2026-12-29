// UK-093. Additional context on the same immutable KAT model. A narrow
// expert draft may propose tokens but never selects which tokens are emitted.
#include "llama.h"
#include "common.h"
#include "ggml-backend.h"
#include <algorithm>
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
using namespace std;
using Clock=chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
static void require(bool pass,const string&msg){if(!pass)throw runtime_error(msg);}
using ctx_ptr=unique_ptr<llama_context,decltype(&llama_free)>;

struct Narrow {
    int k=8, width=0, layer=0, skipped=0, blocks=0;
    string error;
    static bool eval(ggml_tensor *w,bool ask,void *opaque) {
        auto &s=*static_cast<Narrow*>(opaque);constexpr char key[]="ffn_moe_weights-";
        if(ask)return s.width&&w->op==GGML_OP_GET_ROWS&&strncmp(ggml_get_name(w),key,sizeof(key)-1)==0&&
            strspn(ggml_get_name(w)+sizeof(key)-1,"0123456789")==strlen(ggml_get_name(w)+sizeof(key)-1);
        if(!s.error.empty())return true;
        try{
            auto *ids=w->src[1];
            require(key+to_string(s.layer)==ggml_get_name(w)&&w->op==GGML_OP_GET_ROWS&&
                w->type==GGML_TYPE_F32&&w->ne[0]==1&&w->ne[1]==8&&w->ne[2]==s.width&&w->nb[1]==4&&
                ids&&ids->ne[0]==8&&ids->ne[1]==s.width&&ids->nb[0]==4&&ids->type==GGML_TYPE_I32&&
                ids->buffer&&w->buffer&&ggml_backend_buffer_is_host(ids->buffer)&&ggml_backend_buffer_is_host(w->buffer),
                "unexpected draft MoE topology "+string(ggml_get_name(w))+" B="+to_string(w->ne[2])+" expected "+to_string(s.width));
            ++s.layer;
            for(int i=0;i<s.width;i++){
                float p[8];int32_t chosen[8];
                ggml_backend_tensor_get(w,p,i*w->nb[2],sizeof p);
                ggml_backend_tensor_get(ids,chosen,i*ids->nb[1],sizeof chosen);
                for(int j=0;j<8;j++) {
                    require(chosen[j]>=0&&chosen[j]<256&&isfinite(p[j])&&p[j]>=0&&
                        (!j?p[j]>0:p[j]<=p[j-1]+1e-6f),"draft router order");
                }
                for(int j=s.k;j<8;j++){p[j]=0;chosen[j]=-1;++s.skipped;}
                if(s.k<8){
                    ggml_backend_tensor_set(w,p,i*w->nb[2],sizeof p);
                    ggml_backend_tensor_set(ids,chosen,i*ids->nb[1],sizeof chosen);
                }
            }
        } catch(const exception &e) {s.error=e.what();}
        return true;
    }
    void predict(llama_context *c, common_batch &b){
        layer=0;width=b.size();blocks+=width;
        require(width>0&&width<=9,"draft width");
        require(!llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b.get()),"draft decode");
        llama_synchronize(c);
        require(error.empty()&&layer==40,"draft layers="+to_string(layer)+" "+error);
        width=0;
    }
};
static int argmax(llama_context*c,int i,int V){
    auto *p=llama_get_logits_ith(c,i);require(p,"missing logits");
    int tok=max_element(p,p+V)-p;
    require(isfinite(p[tok]),"invalid logit");return tok;
}
static void run(int argc,char **argv){
    require(argc==7,"self_probe MODEL cases.tsv NEW.jsonl cap width threads");
    const int cap=stoi(argv[4]),W=stoi(argv[5]),threads=stoi(argv[6]);
    require(cap>1&&cap<=256&&W>=1&&W<=8&&threads>0&&threads<=12,"bad limits");
    setenv("KETTLE_TWOSTAGE_HEAD","0",1);
    vector<pair<string,string>> cases;string row;
    ifstream input(argv[2]);
    while(getline(input,row)){
        auto tab=row.find('\t');
        require(tab!=string::npos&&tab>0&&row.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-")==tab,"bad label");
        string text=row.substr(tab+1);
        for(size_t i=0;(i=text.find("\\n",i))!=string::npos;i++)text.replace(i,2,"\n");
        cases.emplace_back(row.substr(0,tab),text);
    }
    require(!cases.empty()&&!ifstream(argv[3]).good(),"missing prompts or output exists");
    ofstream out(argv[3]);out.exceptions(ios::badbit|ios::failbit);out<<setprecision(10);
    llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=false;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    auto *m=model.get();require(m&&llama_model_n_layer(m)==40,"KAT load");
    auto *v=llama_model_get_vocab(m);int V=llama_vocab_n_tokens(v);require(V==248320,"wrong vocabulary");
    Narrow prune;
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq=W;
    ctx_ptr target(llama_init_from_model(m,cp),llama_free);
    auto *t=target.get();require(t&&int(llama_n_rs_seq(t))>=W,"target rollback");
    cp.n_seq_max=2;cp.kv_unified=true;cp.n_rs_seq=0;
    cp.cb_eval=Narrow::eval;cp.cb_eval_user_data=&prune;
    ctx_ptr draft(llama_init_from_model(m,cp),llama_free);
    auto *d=draft.get();require(d,"secondary KAT context");
    auto *mem=llama_get_memory(d);
    for(int k:{0,2,4,1,8})for(auto &item:cases){
        auto prompt=common_tokenize(t,item.second,true,false);
        require(prompt.size()>1&&prompt.size()<=256,"prompt length");
        int last=prompt.back();prompt.pop_back();
        llama_memory_clear(llama_get_memory(t),true);llama_memory_clear(mem,true);
        prune={};prune.k=k;
        common_batch b(t),db(d);
        auto begin=Clock::now();
        for(int i=0;i<int(prompt.size());i++)b.add(prompt[i],i,0,false);
        require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,b.get()),"prefill");llama_synchronize(t);
        if(k) {
            db.clear();
            for(int i=0;i<int(prompt.size());i++)db.add(prompt[i],i,0,false);
            int prefill_rc=llama_process(d,LLAMA_PROCESS_TYPE_DECODE,db.get());
            require(!prefill_rc,"draft prefill rc="+to_string(prefill_rc));llama_synchronize(d);
        }
        double pre=elapsed(begin),ds=0,ts=0;
        vector<int> tokens;
        int steps=0,proposed=0,accepted=0;
        bool eog=false;
        begin=Clock::now();
        while(int(tokens.size())<cap&&!eog){
            int past=int(prompt.size()),budget=min(W,cap-int(tokens.size())-1);
            vector<int> guesses;
            auto tick=Clock::now();
            if(k&&budget>0){
                // Sequence 0 receives only accepted history. Sequence 1 is
                // a disposable copy for guesses beyond the first one.
                db.clear();
                int start=llama_memory_seq_pos_max(mem,0)+1;
                require(start<=past&&start>=past-W,"draft out of sync");
                // Keep all sync rows through the last MoE. A masked prefix
                // otherwise crops layer 39 to one row before its router.
                for(int i=start;i<past;i++)db.add(prompt[i],i,0,true);
                db.add(last,past,0,true);prune.predict(d,db);
                guesses.push_back(argmax(d,-1,V));
                if(budget>1&&!llama_vocab_is_eog(v,guesses.back())){
                    llama_memory_seq_cp(mem,0,1,0,-1);
                    require(llama_memory_seq_pos_max(mem,1)==past,"scratch fork");
                    while(int(guesses.size())<budget&&!llama_vocab_is_eog(v,guesses.back())){
                        db.clear();db.add(guesses.back(),past+int(guesses.size()),1,true);
                        prune.predict(d,db);
                        guesses.push_back(argmax(d,-1,V));
                    }
                    require(llama_memory_seq_rm(mem,1,0,-1)&&llama_memory_seq_pos_max(mem,0)==past,"scratch removal");
                }
            }
            ds+=elapsed(tick);tick=Clock::now();
            b.clear();b.add(last,past,0,true);
            for(int j=0;j<int(guesses.size());j++)b.add(guesses[j],past+1+j,0,true);
            require(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,b.get()),"verify");llama_synchronize(t);
            ts+=elapsed(tick);
            size_t a=0;
            for(;;){
                int tok=argmax(t,int(a),V);
                tokens.push_back(tok);prompt.push_back(last);last=tok;eog=llama_vocab_is_eog(v,tok);
                if(eog||a==guesses.size()||guesses[a]!=tok)break;
                ++a;
            }
            proposed+=guesses.size();accepted+=a;++steps;
            if(llama_memory_seq_pos_max(llama_get_memory(t),0)>=int(prompt.size()))
                require(llama_memory_seq_rm(llama_get_memory(t),0,prompt.size(),-1),"target rollback");
        }
        const double seconds=elapsed(begin);
        require(int(tokens.size())==steps+accepted&&prune.skipped==prune.blocks*(8-k)*40,"accounting");
        out<<"{\"case\":\""<<item.first<<"\",\"mode\":\""<<(k?"top"+to_string(k):"none")
           <<"\",\"width\":"<<W<<",\"threads\":"<<threads<<",\"draft_k\":"<<k<<",\"draft_positions\":"<<prune.blocks
           <<",\"skipped\":"<<prune.skipped<<",\"steps\":"<<steps<<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted
           <<",\"prefill_s\":"<<pre<<",\"draft_s\":"<<ds<<",\"target_s\":"<<ts<<",\"gen_n\":"<<tokens.size()
           <<",\"decode_s\":"<<seconds<<",\"tps\":"<<tokens.size()/seconds<<",\"eog\":"<<eog<<",\"tokens\":[";
        for(size_t j=0;j<tokens.size();j++)out<<(j?",":"")<<tokens[j];
        out<<"]}"<<endl;
    }
}
int main(int argc,char **argv){
    try{run(argc,argv);llama_backend_free();return 0;}
    catch(const exception&e){cerr<<e.what()<<"\n";return 1;}
}
