#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>

using namespace std;
using Clock = chrono::steady_clock;
static double since(Clock::time_point t) { return chrono::duration<double>(Clock::now()-t).count(); }
static void check(bool ok, string why) { if (!ok) throw runtime_error(why); }
static string metadata(llama_model *m, const string &key) {
    char buf[256]={};
    int n=llama_model_meta_val_str(m,key.c_str(),buf,sizeof(buf));
    check(n>0 && n<int(sizeof(buf)),"missing or long metadata "+key);
    return buf;
}
struct Trace {
    int L=0, E=0, K=0, n=0;
    uint64_t topk_count=0, sort_count=0;
    vector<int32_t> slots;
    string error;
    void reset(int N) {
        n=N;
        slots.assign(L*n*K,-1);
    }
    int32_t &at(int l,int t,int k) { return slots[(l*n+t)*K+k]; }
    static bool capture(ggml_tensor *a,bool ask,void *arg) {
        auto &self=*static_cast<Trace *>(arg);
        const char *name=ggml_get_name(a);
        // The CPU top-k is a strided view into the sorted expert IDs. Capture
        // both names since graph optimizers can elide the no-op view node.
        const bool view=strncmp(name,"ffn_moe_topk-",13)==0;
        const bool sort=strncmp(name,"ffn_moe_argsort-",16)==0;
        if(ask) return view || sort;
        if(!self.error.empty()) return true;
        try {
            char *end=nullptr;
            long l=strtol(name+(view?13:16),&end,10);
            check((view || sort) && !*end && l>=0 && l<self.L,"bad MoE label");
            check(a->type==GGML_TYPE_I32 && a->nb[0]==sizeof(int32_t) &&
                  a->ne[0]==(view?self.K:self.E) && a->ne[1]==self.n &&
                  a->ne[2]==1 && a->ne[3]==1,"unexpected router shape");
            if(view) self.topk_count++; else self.sort_count++;
            vector<int32_t> ids(self.K);
            for(int i=0;i<self.n;i++) {
                ggml_backend_tensor_get(a,ids.data(),i*a->nb[1],self.K*sizeof(int32_t));
                for(int j=0;j<self.K;j++) {
                    auto &out=self.at(l,i,j);
                    check(ids[j]>=0 && ids[j]<self.E && find(ids.begin(),ids.begin()+j,ids[j])==ids.begin()+j,"bad expert");
                    check(out==-1 || out==ids[j],"top-k disagrees with argsort");
                    out=ids[j];
                }
            }
        } catch(const exception &e) {
            self.error=string(e.what())+" "+name+" ["+to_string(a->ne[0])+","+to_string(a->ne[1])+"]";
        }
        return true;
    }
};
struct Summary {
    int count=0, correct=0, pp=0, tg=0;
    double nll=0, elapsed=0, pp_s=0, tg_s=0;
    void write(ostream &o) const {
        check(count && elapsed>0,"missing split");
        o<<"{\"positions\":"<<count<<",\"nll\":"<<nll/count<<",\"ppl\":"<<exp(nll/count)
         <<",\"top1_accuracy\":"<<double(correct)/count<<",\"decode_seconds\":"<<elapsed
         <<",\"prefill_positions\":"<<pp<<",\"prefill_seconds\":"<<pp_s
         <<",\"forced_positions\":"<<tg<<",\"forced_seconds\":"<<tg_s
         <<",\"positions_per_second\":"<<count/elapsed<<"}";
    }
};
static int run(int argc,char **argv) {
    check(argc>=4 && argc<=7,"usage: probe MODEL prompts.tsv OUTPREFIX [threads=4] [batch=32] [trace|scores]");
    string prefix=argv[3], mode=argc>6?argv[6]:"trace";
    int threads=argc>4?stoi(argv[4]):4, B=argc>5?stoi(argv[5]):32;
    check((mode=="trace"||mode=="scores") && threads>0 && threads<=64 && B>0 && B<=128,"bad arguments");
    bool tracing=mode=="trace";
    int tail=getenv("PROBE_TAIL") ? stoi(getenv("PROBE_TAIL")) : 8;
    check(tail>=0 && tail<=1024,"invalid PROBE_TAIL");
    ifstream corpus(argv[2]); check(corpus.is_open(),"missing input");
    for(auto suffix:{".json",".routes.csv",".scores.csv"}) check(!ifstream(prefix+suffix).good(),"output exists "+prefix+suffix);
    vector<pair<string,string>> prompts;
    string row;
    while(getline(corpus,row)) {
        auto tab=row.find('\t'); string split=row.substr(0,tab);
        check((split=="fit"||split=="holdout") && tab!=string::npos && tab+1<row.size(),"bad TSV row");
        string text=row.substr(tab+1);
        for(size_t p=0;(p=text.find("\\n",p))!=string::npos;p++) text.replace(p,2,"\n");
        prompts.emplace_back(split,text);
    }
    check(!prompts.empty(),"empty prompts");
    ggml_backend_load_all();
    llama_backend_init();
    auto start=Clock::now();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    check(bool(model),"model load failed");
    auto *m=model.get();
    Trace state;
    auto arch=metadata(m,"general.architecture");
    state.L=llama_model_n_layer(m);
    state.E=stoi(metadata(m,arch+".expert_count"));
    state.K=stoi(metadata(m,arch+".expert_used_count"));
    check(state.L>0 && state.L<=256 && state.E>0 && state.E<=2048 && state.K>0 && state.K<=state.E,"model geometry");
    cerr<<"layers="<<state.L<<" experts="<<state.E<<" used="<<state.K<<"\n";
    auto cp=llama_context_default_params();
    cp.n_ctx=1024; cp.n_batch=B; cp.n_ubatch=B; cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_Q4_0;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if(tracing){cp.cb_eval=Trace::capture; cp.cb_eval_user_data=&state;}
    unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m,cp),llama_free);
    check(bool(ctx),"context load failed");
    auto *c=ctx.get();
    double load=since(start);
    unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(c),llama_batch_ext_free);
    auto *b=batch.get(); check(b,"batch init");
    auto *v=llama_model_get_vocab(m); int V=llama_vocab_n_tokens(v);
    ofstream routes, scores;
    routes.exceptions(ios::failbit|ios::badbit); scores.exceptions(ios::failbit|ios::badbit);
    if(tracing){routes.open(prefix+".routes.csv"); routes<<"split,prompt,token,layer,rank,expert\n";}
    scores.open(prefix+".scores.csv"); scores<<setprecision(12)<<"split,prompt,token,input,next,top1,nll\n";
    map<string,Summary> sums;
    int p=0;
    for(const auto &pair:prompts) {
        auto &split=pair.first; auto &text=pair.second;
        auto &summary=sums[split];
        llama_memory_clear(llama_get_memory(c),true);
        vector<llama_token> ids(text.size()+16);
        int n=llama_tokenize(v,text.data(),text.size(),ids.data(),ids.size(),true,false);
        check(n>=2 && n<=1024,"bad token count "+to_string(n));
        int prefill=max(0,n-1-tail);
        int chunk;
        for(int pos=0;pos<n-1;pos+=chunk){
            chunk=pos<prefill ? min(B,prefill-pos) : 1;
            if(tracing) state.reset(chunk);
            llama_batch_ext_clear(b);
            for(int i=0;i<chunk;i++){
                llama_pos here=pos+i;
                check(llama_batch_ext_add_token(b,0,ids[here])==i && llama_batch_ext_set_pos(b,i,&here) && llama_batch_ext_set_output_logits(b,i,true),"batch add");
            }
            auto t=Clock::now();
            check(llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b)==0,"decode failed");
            llama_synchronize(c);
            double sec=since(t);
            summary.elapsed+=sec;
            if(pos<prefill) {summary.pp+=chunk; summary.pp_s+=sec;}
            else {summary.tg+=chunk; summary.tg_s+=sec;}
            if(tracing) {
                check(state.error.empty(),state.error);
                for(int i=0;i<chunk;i++)for(int l=0;l<state.L;l++)for(int k=0;k<state.K;k++){
                    auto id=state.at(l,i,k);
                    check(id>=0,"missing route layer "+to_string(l));
                    routes<<split<<','<<p<<','<<pos+i<<','<<l<<','<<k<<','<<id<<'\n';
                }
            }
            for(int i=0;i<chunk;i++) {
                auto logits=llama_get_logits_ith(c,i); check(logits,"missing logits");
                int best=max_element(logits,logits+V)-logits, target=ids[pos+i+1];
                double peak=logits[best], total=0;
                for(int j=0;j<V;j++) total+=exp(double(logits[j])-peak);
                double nll=log(total)+peak-logits[target];
                check(isfinite(nll) && nll>=0 && nll<700,"invalid NLL");
                summary.count++; summary.nll+=nll; summary.correct+=(target==best);
                scores<<split<<','<<p<<','<<pos+i<<','<<ids[pos+i]<<','<<target<<','<<best<<','<<nll<<'\n';
            }
        }
        p++;
    }
    if(tracing) routes.close();
    scores.close();
    ofstream report; report.exceptions(ios::failbit|ios::badbit);report.open(prefix+".json");
    report<<setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"n_layer\":"<<state.L<<",\"n_expert\":"<<state.E
          <<",\"top_k\":"<<state.K<<",\"topk_callbacks\":"<<state.topk_count<<",\"sort_callbacks\":"<<state.sort_count
          <<",\"forced_tail\":"<<tail<<",\"threads\":"<<threads<<",\"batch\":"<<B<<",\"load_seconds\":"<<load;
    for(const auto &s:sums) {report<<",\""<<s.first<<"\":"; s.second.write(report);}
    report<<"}\n"; report.close();
    return 0;
}
int main(int argc,char **argv) {
    try { int result=run(argc,argv); llama_backend_free();return result; }
    catch(const exception &e) {cerr<<"trace probe: "<<e.what()<<'\n';return 1;}
}
