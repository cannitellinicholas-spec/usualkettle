// KAT-Coder M06. Capture hidden rows once, run isolated native CPU head graphs
// in independent processes, and test real 64-row centroid screening.
#include "llama.h"
#include "common.h"
#include "ggml-cpu.h"
#include "projection.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <array>
#include <set>
#include <string>

using namespace std;
using draft::dim;
using draft::vocab;
using draft::check;
using Clock=chrono::steady_clock;
double secs(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
struct Capture {
    int n=0, hits=0;
    vector<float> hidden;
    string error;
    static bool eval(ggml_tensor *a,bool ask,void *ctx) {
        auto &s=*static_cast<Capture*>(ctx);
        if(ask) return strcmp(ggml_get_name(a),"result_norm")==0;
        if(a->type!=GGML_TYPE_F32||a->ne[0]!=dim||a->ne[1]<s.n||a->ne[2]!=1||a->ne[3]!=1||
           a->nb[0]!=sizeof(float)||!a->buffer||!ggml_backend_buffer_is_host(a->buffer)) {
            s.error="unexpected result_norm";
            return true;
        }
        ++s.hits;
        for(int i=0;i<s.n;i++)
            ggml_backend_tensor_get(a,s.hidden.data()+i*dim,(a->ne[1]-s.n+i)*a->nb[1],dim*sizeof(float));
        return true;
    }
};
static void capture(const char *path,const char *cases,int depth,int threads){
    Capture state; state.n=depth;state.hidden.resize(depth*dim);
    llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=false;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(path,mp),llama_model_free);
    check(bool(model)&&llama_vocab_n_tokens(llama_model_get_vocab(model.get()))==vocab,"KAT model");
    auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_Q4_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval=Capture::eval;cp.cb_eval_user_data=&state;
    unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    auto *c=ctx.get();check(c,"context init");
    ifstream in(cases);string row;ofstream out("hidden.bin",ios::binary);
    out.exceptions(ios::badbit|ios::failbit);
    int count=0;
    while(getline(in,row)) {
        auto split=row.find('\t');check(split!=string::npos,"bad case");
        auto text=row.substr(split+1);
        for(size_t i=0;(i=text.find("\\n",i))!=string::npos;i++)text.replace(i,2,"\n");
        auto toks=common_tokenize(c,text,true,false); int n=int(toks.size());
        check(n>=depth&&n<=256,"prompt length");
        llama_memory_clear(llama_get_memory(c),true);
        common_batch b(c);for(int i=0;i<n;i++) b.add(toks[i],i,0,i>=n-depth);
        state.hits=0;
        check(!llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b.get()),"prefill");
        llama_synchronize(c);
        check(state.hits==1&&state.error.empty(),"capture failed "+state.error+" hits "+to_string(state.hits));
        for(int i=0;i<depth;i++) {
            auto *p=llama_get_logits_ith(c,i-depth);check(p,"missing raw logits");
            out.write(reinterpret_cast<char*>(state.hidden.data()+i*dim),dim*sizeof(float));
            out.write(reinterpret_cast<char*>(p),vocab*sizeof(float));
            ++count;
        }
        cout<<"case="<<row.substr(0,split)<<" rows="<<depth<<" cumulative="<<count<<endl;
    }
    check(count>0,"no inputs");
}
struct Input {
    ifstream f{"hidden.bin",ios::binary};
    vector<float> x=vector<float>(dim), raw=vector<float>(vocab);
    bool next() {
        if(f.peek()==EOF) return false;
        f.read(reinterpret_cast<char*>(x.data()),dim*sizeof(float));
        f.read(reinterpret_cast<char*>(raw.data()),vocab*sizeof(float));
        check(bool(f),"short capture");return true;
    }
};
static void native(const char *path,int threads) {
    ggml_cpu_init();
    draft::Projection head;head.prepare(path,vocab,false);
    auto *w=head.matrix;ggml_set_name(w,"output.weight");
    draft::Projection::Context ctx(ggml_init({32*1024*1024,nullptr,false}),ggml_free);
    auto *x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,dim,1);
    auto *y=ggml_mul_mat(ctx.get(),w,x);
    auto *g=ggml_new_graph(ctx.get());ggml_build_forward_expand(g,y);
    auto plan=ggml_graph_plan(g,threads,nullptr);vector<uint8_t> scratch(plan.work_size);
    plan.work_data=scratch.data();
    Input src;int i=0;
    ofstream out("computed.bin",ios::binary);out.exceptions(ios::badbit|ios::failbit);
    cout<<"row,head_seconds,capture_top1,replay_top1,capture_max_abs_delta\n";
    while(src.next()){
        memcpy(x->data,src.x.data(),dim*sizeof(float));
        auto t=Clock::now();check(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"head graph");
        double dt=secs(t);
        auto *p=static_cast<float*>(y->data);
        double maxerr=0;
        for(int j=0;j<vocab;j++){
            check(isfinite(p[j])&&isfinite(src.raw[j]),"nonfinite logits");
            maxerr=max(maxerr,abs(double(p[j])-src.raw[j]));
        }
        out.write(reinterpret_cast<char*>(p),vocab*sizeof(float));
        cout<<i++<<","<<dt<<","<<max_element(src.raw.begin(),src.raw.end())-src.raw.begin()<<","<<max_element(p,p+vocab)-p<<","<<maxerr<<"\n";
    }
    check(i>0,"no activation rows");
}
static vector<int> top(const vector<float>&p,int k){
    vector<int> ids(vocab);iota(ids.begin(),ids.end(),0);
    partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int i,int j){return p[i]>p[j]||(p[i]==p[j]&&i<j);});
    ids.resize(k);return ids;
}
static void compare(const string &ref,const string &alt) {
    ifstream f(ref,ios::binary),g(alt,ios::binary);
    vector<float> a(vocab),b(vocab);int row=0;
    cout<<"row,temperature,ref_top1,alt_top1,top10_overlap,top40_overlap,changed_logits,changed_cold,raised,lowered,max_abs_delta,max_abs_cold,tvd,top40_tvd,ref_cold_mass,alt_cold_mass,ref_outside_top40_mass,alt_outside_ref_top40_mass\n";
    while(f.peek()!=EOF){
        f.read(reinterpret_cast<char*>(a.data()),vocab*sizeof(float));g.read(reinterpret_cast<char*>(b.data()),vocab*sizeof(float));
        check(bool(f)&&bool(g),"truncated comparison");
        auto ta=top(a,40),tb=top(b,40);
        vector<bool> ina(vocab),inb(vocab);int common10=0,common40=0;
        for(int j=0;j<40;j++){
            ina[ta[j]]=true;inb[tb[j]]=true;
            common10+=j<10&&find(tb.begin(),tb.begin()+10,ta[j])!=tb.begin()+10;
            common40+=find(tb.begin(),tb.end(),ta[j])!=tb.end();
        }
        int changed=0,cold=0,up=0,down=0;double maxerr=0,maxcold=0;
        for(int j=0;j<vocab;j++){
            changed+=a[j]!=b[j];cold+=j>=32768&&a[j]!=b[j];up+=b[j]>a[j];down+=b[j]<a[j];
            maxerr=max(maxerr,abs(double(b[j])-a[j]));
            if(j>=32768)maxcold=max(maxcold,abs(double(b[j])-a[j]));
        }
        for(double temp:{.7,1.0}){
            vector<double> p(vocab),q(vocab);
            double pa=0,pb=0,ca=0,cb=0;
            for(int j=0;j<vocab;j++){
                p[j]=exp((double(a[j])-a[ta[0]])/temp);q[j]=exp((double(b[j])-b[tb[0]])/temp);
                pa+=p[j];pb+=q[j];if(ina[j])ca+=p[j];if(inb[j])cb+=q[j];
            }
            double tv=0,tv40=0,taila=0,tailb=0,outa=0,outb=0;
            for(int j=0;j<vocab;j++){
                double x=p[j]/pa,y=q[j]/pb;
                tv+=abs(x-y)*.5;tv40+=abs((ina[j]?p[j]/ca:0)-(inb[j]?q[j]/cb:0))*.5;
                if(j>=32768){taila+=x;tailb+=y;}
                if(!ina[j]){outa+=x;outb+=y;}
            }
            cout<<row<<","<<temp<<","<<ta[0]<<","<<tb[0]<<","<<common10<<","<<common40<<","<<changed<<","<<cold<<","<<up<<","<<down<<","<<maxerr<<","<<maxcold<<","<<tv<<","<<tv40<<","<<taila<<","<<tailb<<","<<outa<<","<<outb<<"\n";
        }
        ++row;
    }
    check(row&&g.peek()==EOF,"unpaired comparison");
}
#include "centroid.h"
int main(int argc,char**argv){
    try {
        check(argc>=4,"head_probe capture|native|compare|centroid");cout<<setprecision(10);
        string mode=argv[1];
        if(mode=="capture"&&argc==6) {
            const int n=stoi(argv[4]),threads=stoi(argv[5]);
            check(n>0&&n<=16&&threads>0&&threads<=16,"bad depth or threads");
            capture(argv[2],argv[3],n,threads);llama_backend_free();
        } else if(mode=="native") native(argv[2],stoi(argv[3]));
        else if(mode=="compare") compare(argv[2],argv[3]);
        else if(mode=="centroid") centroid(argv[2],stoi(argv[3]));
        else throw runtime_error("bad mode");
    } catch(const exception&e){cerr<<e.what()<<"\n";return 1;}
    return 0;
}
