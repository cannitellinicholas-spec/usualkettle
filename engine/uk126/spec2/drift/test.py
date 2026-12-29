"""Exercise real replay scheduling and reporting against a disposable fake backend.

No model, timings or artificial performance estimates are retained. Three deterministic
runs check baseline behavior and detection of two deliberately injected failures.
"""
from pathlib import Path
import os, tempfile, subprocess, sys
sys.dont_write_bytecode=True
from report import summary
HERE=Path(__file__).resolve().parent
PRELUDE=r"""
#include <vector>
#include <string>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <cassert>
using llama_token=int;
using llama_tokens=std::vector<int>;
using std::size_t;
constexpr int GGML_TYPE_Q4_0=3, LLAMA_FLASH_ATTN_TYPE_ENABLED=1,LLAMA_PROCESS_TYPE_DECODE=1;
struct llama_model{};
struct mp { int n_gpu_layers; bool load_mtp; };
struct cp {
    int n_ctx,n_batch,n_ubatch,n_threads,n_threads_batch,type_k,type_v,flash_attn_type;
    uint32_t n_rs_seq;
};
struct llama_context {
    uint32_t rs;
    llama_tokens history;
    std::vector<std::vector<float>> logits;
    int stale=0;
    llama_tokens expected;
    int prompt=0;
};
void llama_backend_init(){} void llama_backend_free(){} void ggml_backend_load_all(){}
mp llama_model_default_params(){return {};}
cp llama_context_default_params(){return {};}
llama_model *llama_model_load_from_file(const char*,mp){return new llama_model;}
void llama_model_free(llama_model*m){delete m;}
int llama_model_n_layer_nextn(llama_model*){return 1;}
int llama_model_get_vocab(llama_model*){return 0;}
int llama_vocab_n_tokens(int){return 80000;}
llama_context* llama_init_from_model(llama_model*,cp p){auto t=new llama_context;t->rs=p.n_rs_seq;return t;}
uint32_t llama_n_rs_seq(llama_context*t){return t->rs;}
void llama_free(llama_context*t){delete t;}
void llama_set_embeddings_nextn(llama_context*,bool,bool){}
llama_context* llama_get_memory(llama_context*t){return t;}
void llama_memory_clear(llama_context*t,bool){t->history.clear();t->logits.clear();t->stale=0;}
llama_tokens common_tokenize(llama_context*t,const std::string&s,bool,bool){
    bool logic=s.find("An array")==0;t->prompt=logic?40:50;
    if(logic)t->expected={369,279,30308,314,23173,24959,25,271,75370,198,16,28,16,46227};
    else t->expected={830,348,830,364,830,303,2663,8,198,18549};
    t->expected.push_back(42); // unused final output from speculative lookahead
    return llama_tokens(t->prompt,7);
}
bool llama_memory_seq_rm(llama_context*t,int seq,int pos,int end){
    assert(seq==0 && end==-1 && t->rs==3 && int(t->history.size())==pos+3);
    if(std::getenv("STALE"))t->stale=t->history.back();
    t->history.resize(pos);return true;
}
int llama_memory_seq_pos_max(llama_context*t,int){return int(t->history.size())-1;}
struct common_batch {
    llama_tokens ids;
    int pos=-1;
    bool emit=false;
    explicit common_batch(llama_context*){}
    void clear(){ids.clear();pos=-1;}
    void add(int tok,int p,int seq,bool output){
        assert(seq==0);if(ids.empty()){pos=p;emit=output;}
        assert(p==pos+int(ids.size()) && output==emit);ids.push_back(tok);
    }
    common_batch&get(){return *this;}
};
void llama_synchronize(llama_context*){}
int llama_process(llama_context*t,int,common_batch&b){
    assert(b.pos==int(t->history.size()));t->logits.clear();
    for(int token:b.ids){
        t->history.push_back(token);
        if(!b.emit)continue;
        int row=int(t->history.size())-t->prompt;
        assert(row>=0&&row<int(t->expected.size()));
        std::vector<float> v(80000,-1);
        v[t->expected.at(row)]=10;
        if(std::getenv("LEAK"))v[0]=float(b.ids.back())/1e6f;
        if(std::getenv("STALE"))v[1]=float(t->stale)/1e6f;
        t->logits.push_back(std::move(v));
    }
    return 0;
}
float *llama_get_logits_ith(llama_context *t,int row){return t->logits.at(row).data();}
"""
with tempfile.TemporaryDirectory(dir=HERE) as d:
    p=Path(d)
    (p/"llama.h").write_text(PRELUDE)
    (p/"common.h").write_text("")
    exe=p/"probe"
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-I",str(p),str(HERE/"audit.cpp"),"-o",str(exe)],check=True)
    for tag in ("CLEAN","LEAK","STALE"):
        env=dict(KETTLE_TWOSTAGE_HEAD="0",**{tag:"1"})
        output=p/(tag+".ndjson")
        subprocess.run([str(exe),"none",str(HERE/"cases.tsv"),str(output),"4","30"],env=env,check=True)
        result=summary(output.read_bytes())
        assert not result["issues"] and result["trials"]==18
        for case in result["cases"]:
            assert bool(case["future_changed_at_anchor"]["changed"])==(tag=="LEAK")
            assert bool(case["future_changed_after_trim"]["changed"])==(tag=="STALE")
        print(tag,"two test cases, nine interventions, synthetic checks passed")
