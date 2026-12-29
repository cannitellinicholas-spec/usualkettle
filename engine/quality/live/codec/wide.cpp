// CPU-only partial-model quality assay. This graph deliberately pays for two
// GEMVs. Its elapsed time cannot be interpreted as inference throughput.
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "arms.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <set>

using namespace std;
using uk::require;
using uk::K;
using uk::N;
using uk::E;
using uk::Experts;
using uk::selected;

static Experts read_experts(const char *path, ggml_type want) {
    unique_ptr<gguf_context,decltype(&gguf_free)> model(gguf_init_from_file(path,{true,nullptr}),gguf_free);
    auto *g=model.get(); require(g,"cannot parse model directory");
    auto id=gguf_find_tensor(g,uk::weight_name);
    require(id>=0 && gguf_get_tensor_type(g,id)==want,"wrong model or missing expert tensor");
    auto ne=gguf_get_tensor_ne(g,id);
    require(ne[0]==K && ne[1]==N && ne[2]==E && ne[3]==1,"wrong expert shape");
    size_t bytes=ggml_row_size(want,K)*N;
    require(gguf_get_tensor_size(g,id)==bytes*E,"wrong expert tensor size");
    auto offset=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id);
    auto *tr=ggml_get_type_traits(want);
    require(tr && tr->to_float,"missing decoder");
    ifstream in(path,ios::binary);
    in.exceptions(ios::badbit|ios::failbit);
    vector<uint8_t> buf(bytes);
    Experts out;
    for(int e:selected) {
        in.seekg(offset+bytes*e);in.read(reinterpret_cast<char*>(buf.data()),bytes);
        auto &a=out[e]; a.resize(K*N);
        tr->to_float(buf.data(),a.data(),K*N);
        for(float x:a) require(isfinite(x),"bad source weights");
    }
    return out;
}
static int run(int argc,char **argv) {
    require(argc>=5 && argc<=7,"usage: codec_probe FIXED.gguf APEX.gguf prompts.tsv OUTPREFIX [threads=4] [all|more|both|001,006ls,...]");
    string prefix=argv[4], selector=argc>6?argv[6]:"all";
    int threads=argc>5?stoi(argv[5]):4;
    require(threads>0 && threads<=16,"bad thread count");
    vector<string> arms={"stock","fixed","apex"};
    if(selector=="more" || selector=="all" || selector=="both") {
        if(selector!="more") for(auto f:uk::formats) arms.emplace_back(f.name);
        if(selector!="all") arms.insert(arms.end(),uk::more.begin(),uk::more.end());
    }
    else {
        istringstream input(selector);string mode;
        while(getline(input,mode,',')) {
            if(find(uk::more.begin(),uk::more.end(),mode)!=uk::more.end())arms.push_back(mode);
            else arms.emplace_back(uk::find(mode).name);
        }
    }
    require(arms.size()>3 && set<string>(arms.begin(),arms.end()).size()==arms.size(),"empty or duplicate arms");
    bool extra=any_of(arms.begin(),arms.end(),[](const auto &a){
        return find(uk::more.begin(),uk::more.end(),a)!=uk::more.end();
    });
    if(extra)arms.insert(find_if(arms.begin(),arms.end(),[](const auto &a){
        return find(uk::more.begin(),uk::more.end(),a)!=uk::more.end();
    }),"fit");
    ifstream data(argv[3]); vector<pair<int,string>> cases,calibration;
    string line;int p=0;
    while(getline(data,line)) {
        auto tab=line.find('\t');
        require(tab!=string::npos && tab+1<line.size(),"malformed TSV");
        string split=line.substr(0,tab), text=line.substr(tab+1);
        require(split=="fit"||split=="holdout","unknown split");
        if(split=="holdout" || extra) {
            for(size_t pos=0;(pos=text.find("\\n",pos))!=string::npos;pos++) text.replace(pos,2,"\n");
            (split=="holdout"?cases:calibration).emplace_back(p,text);
        }
        p++;
    }
    require(!cases.empty(),"missing holdout");
    for(auto suffix:{".scores.csv",".jsonl"}) require(!ifstream(prefix+suffix).good(),"output exists");
    ofstream scores,report; scores.exceptions(ios::badbit|ios::failbit);report.exceptions(ios::badbit|ios::failbit);
    scores.open(prefix+".scores.csv"); report.open(prefix+".jsonl");
    scores<<setprecision(13)<<"arm,prompt,token,input,next,top1,nll,replaced_routes\n";report<<setprecision(13);
    setenv("KETTLE_KQ3S_WHT","0",1);
    setenv("KETTLE_TWOSTAGE_HEAD","0",1);
    ggml_backend_load_all(); llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    auto *m=model.get();require(m && llama_model_n_layer(m)==40,"expected 40-layer KAT-Coder");
    auto *v=llama_model_get_vocab(m);int V=llama_vocab_n_tokens(v);
    auto apex=read_experts(argv[2],GGML_TYPE_Q6_K);
    constexpr int B=32;
    vector<int> baseline,control;
    int stock_hits=0;
    uk::Study study;
    for(const string &arm:arms) {
        uk::Hook hook;
        bool fit=arm=="fit";
        hook.stock=arm=="stock" || fit;
        if(fit)hook.capture=&study.fit;
        study.allocation.clear();
        double bpw=3.25;
        if(hook.stock) for(int e:selected) hook.weights[e]={};
        else if(arm=="fixed") {
            hook.weights=read_experts(argv[1],GGML_TYPE_KQ3S_64);
            if(extra)study.fixed=hook.weights;
        }
        else if(find(uk::more.begin(),uk::more.end(),arm)!=uk::more.end())bpw=study.arm(hook,apex,arm);
        else if(arm=="apex") {hook.weights=apex;bpw=8.*ggml_row_size(GGML_TYPE_Q6_K,K)/K;}
        else {
            auto f=uk::find(arm);
            for(auto &entry:apex) {
                auto packed=uk::encode(f,entry.second);
                bpw=8.*packed.size()/(N*K);
                hook.weights[entry.first]=uk::decode(f,packed);
            }
        }
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=B;cp.n_threads=cp.n_threads_batch=threads;
        cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval=uk::Hook::callback;cp.cb_eval_user_data=&hook;
        unique_ptr<llama_context,decltype(&llama_free)> context(llama_init_from_model(m,cp),llama_free);
        auto *c=context.get();require(c,"no context");
        unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(c),llama_batch_ext_free);
        auto *b=batch.get();require(b,"cannot allocate batch");
        int pos=0,correct=0,changed=0,changed_control=0;
        double sum=0;
        for(const auto &item:(fit?calibration:cases)) {
            llama_memory_clear(llama_get_memory(c),true);
            auto &text=item.second;
            vector<llama_token> tokens(text.size()+16);
            int n=llama_tokenize(v,text.data(),text.size(),tokens.data(),tokens.size(),true,false);
            require(n>=2 && n<=1024,"bad token count");
            for(int j=0;j<n-1;j+=B) {
                int chunk=min(B,n-1-j);
                llama_batch_ext_clear(b);
                for(int i=0;i<chunk;i++) {
                    llama_pos here=j+i;
                    require(llama_batch_ext_add_token(b,0,tokens[here])==i && llama_batch_ext_set_pos(b,i,&here)
                         && llama_batch_ext_set_output_logits(b,i,true),"batch failed");
                }
                int before=hook.positions;
                require(!llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b),"decode failed");
                llama_synchronize(c);
                if(!hook.error.empty()) throw runtime_error(hook.error);
                require(hook.positions==before+chunk,"missing or repeated layer 3 callback");
                if(fit)continue;
                for(int i=0;i<chunk;i++) {
                    auto *logits=llama_get_logits_ith(c,i);require(logits,"missing logits");
                    int target=tokens[j+i+1],best=max_element(logits,logits+V)-logits;
                    double peak=logits[best],z=0;
                    for(int k=0;k<V;k++) z+=exp(double(logits[k])-peak);
                    double nll=log(z)+peak-logits[target];
                    require(isfinite(nll) && nll>=0 && nll<700,"non-finite NLL");
                    sum+=nll; correct+=target==best;
                    if(hook.stock) baseline.push_back(best);
                    if(arm=="fixed") control.push_back(best);
                    changed+=baseline.at(pos)!=best;
                    if(!hook.stock) changed_control+=control.at(pos)!=best;
                    scores<<arm<<','<<item.first<<','<<j+i<<','<<tokens[j+i]<<','<<target<<','<<best<<','<<nll<<','<<(hook.stock?0:hook.route_counts.at(pos))<<'\n';
                    pos++;
                }
            }
        }
        if(fit) {
            require(study.fit.size()==apex.size(),"missing fit routes");
            cerr<<"captured "<<hook.hits<<" fit routes at "<<hook.positions<<" positions"<<endl;
            continue;
        }
        if(arm=="139")require(hook.low_hits && hook.low_hits<hook.hits,"gate threshold did not split");
        if(hook.stock) stock_hits=hook.hits;
        require(pos>0 && pos==int(baseline.size()) && hook.positions==pos && hook.hits>0 && hook.hits==stock_hits,"bad coverage or route drift");
        double rel=0;
        if(!hook.stock) {
            require(hook.squared_stock>0 && hook.squared_delta>0,"missing perturbation");
            rel=sqrt(hook.squared_delta/hook.squared_stock);
            require(isfinite(rel) && (arm!="fixed" || rel<0.1),"bad F32 control RMS, inspect operand validity");
        }
        scores.flush();
        report<<"{\"arm\":\""<<arm<<"\",\"layer\":3,\"expert_count\":"<<hook.weights.size()<<",\"selected_bpw\":"<<bpw
            <<",\"fit_experts\":"<<study.fit.size()<<",\"low_routes\":"<<hook.low_hits<<",\"allocation_eighths\":\""<<study.allocation<<"\""
            <<",\"positions\":"<<pos<<",\"callbacks\":"<<hook.calls<<",\"matched_positions\":"<<hook.touched
            <<",\"matched_routes\":"<<hook.hits<<",\"replaced_routes\":"<<(hook.stock?0:hook.hits)<<",\"relative_rmse\":"<<rel
            <<",\"top1_changed_stock\":"<<changed<<",\"top1_changed_fixed\":"<<(hook.stock?-1:changed_control)
            <<",\"top1_correct\":"<<correct<<",\"nll\":"<<sum/pos<<",\"ppl\":"<<exp(sum/pos)<<"}"<<endl;
        cerr<<"completed "<<arm<<" nll="<<sum/pos<<" hits="<<hook.hits<<'\n';
    }
    scores.close();report.close();
    return 0;
}
int main(int argc,char **argv) {
    try {int result=run(argc,argv);llama_backend_free();return result;}
    catch(const exception &e){cerr<<"codec probe: "<<e.what()<<'\n';return 1;}
}
