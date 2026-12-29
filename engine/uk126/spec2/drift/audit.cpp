// Fixed-prefix target-only probe. Two exact token prefixes from r03.
// Requires the full output head. No service, sampling, MTP forward pass or writes to model.
#include "llama.h"
#include "common.h"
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
using Timer=chrono::steady_clock;
using Scores=vector<float>;
using ctx_ptr=unique_ptr<llama_context,decltype(&llama_free)>;
static double elapsed(Timer::time_point t){return chrono::duration<double>(Timer::now()-t).count();}
static void ok(bool x,const string &what){if(!x)throw runtime_error(what);}
struct Trial {string name,text;int n_prompt,idx,other;llama_tokens ids;};
struct Pair {Scores focus,after;};
static Scores copy_row(llama_context *t,int row,int n){
    const float *p=llama_get_logits_ith(t,row);ok(p!=nullptr,"logit row");
    Scores v(p,p+n);
    for(auto x:v)ok(isfinite(x),"nonfinite logits, check full head");
    return v;
}
static void diff(ostream &f,const Scores &a,const Scores &b){
    if(b.empty()){f<<"null";return;}
    double sq=0,ma=0;int changed=0;
    for(size_t i=0;i<a.size();i++){
        const double e=double(a[i])-b[i];
        changed+=e!=0;ma=max(ma,abs(e));sq+=e*e;
    }
    f<<"{\"changed\":"<<changed<<",\"max_abs\":"<<ma<<",\"rms\":"<<sqrt(sq/a.size())<<"}";
}
static void stats(ostream &out,const Scores &x,const Scores &base,const Scores &serial,const Scores &paired,int gold,int alt){
    int top=int(max_element(x.begin(),x.end())-x.begin()),second=top?0:1;
    for(int j=0;j<int(x.size());j++) if(j!=top&&x[j]>x[second])second=j;
    out<<"{\"top\":"<<top<<",\"second\":"<<second<<",\"margin\":"<<x[top]-x[second]
       <<",\"gold\":"<<gold<<",\"gold_gap\":"<<x[top]-x[gold];
    if(alt>=0)out<<",\"other\":"<<alt<<",\"gold_minus_other\":"<<x[gold]-x[alt];
    out<<",\"vs_original\":";diff(out,x,base);
    out<<",\"vs_serial3_nextn\":";diff(out,x,serial);
    out<<",\"vs_futureA\":";diff(out,x,paired);out<<"}";
}
static Pair replay(llama_context *t,const Trial &q,const string &mode,int V){
    llama_memory_clear(llama_get_memory(t),true);
    auto prefix=common_tokenize(t,q.text,true,false);
    ok((int)prefix.size()==q.n_prompt,"prompt changed");
    llama_tokens inputs={prefix.back()};prefix.pop_back();
    inputs.insert(inputs.end(),q.ids.begin(),q.ids.end());
    common_batch batch(t);
    auto process=[&](){
        ok(!llama_process(t,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"decode failure");
        llama_synchronize(t);
    };
    for(int i=0;i<(int)prefix.size();i++)batch.add(prefix[i],i,0,false);
    process();
    int past=(int)prefix.size();
    auto block=[&](int start,int width,bool changed){
        batch.clear();
        for(int j=0;j<width;j++)batch.add(changed&&j?llama_token((inputs[start+j]+1237*j)%V):inputs[start+j],past+j,0,true);
        process();past+=width;
    };
    Pair x;
    for(int i=0;i<=q.idx;){
        int width=1;
        if(mode=="bulk4"||mode=="bulk4_rs0")width=4;
        if(mode=="bulk2")width=2;
        if(mode=="final4"&&i==q.idx-3)width=4;
        bool trim=(mode=="futureA"||mode=="futureB")&&i==q.idx;
        if(trim)width=4;
        block(i,width,trim&&mode=="futureB");
        if(i+width>q.idx)x.focus=copy_row(t,q.idx-i,V);
        if(trim){
            past-=3;
            ok(llama_memory_seq_rm(llama_get_memory(t),0,past,-1),"trim failure");
            ok(llama_memory_seq_pos_max(llama_get_memory(t),0)==past-1,"trim position");
        }
        i+=width;
    }
    ok(past==q.n_prompt+q.idx,"bad forced prefix length");
    block(q.idx+1,1,false);
    x.after=copy_row(t,0,V);return x;
}
static int run(int argc,char **argv){
    ok(argc==6,"drift_probe MODEL cases.tsv OUT.ndjson threads wall_seconds");
    const char *head=getenv("KETTLE_TWOSTAGE_HEAD");
    ok(head&&string(head)=="0"&&!getenv("KETTLE_UK126_MAP"),"require HEAD=0 and unset UK126 map");
    const int threads=stoi(argv[4]),wall=stoi(argv[5]);
    ok(threads>0&&threads<=32&&wall>0,"bad budget");
    vector<Trial> cases;ifstream input(argv[2]);string line;
    while(getline(input,line)){
        Trial q;istringstream s(line);
        ok(bool(s>>q.name>>q.n_prompt>>q.idx>>q.other)&&q.idx>=3&&q.idx<32&&q.idx%4==3,"bad trial");
        for(int j=0;j<q.idx+3;j++){int id;ok(bool(s>>id),"bad id");q.ids.push_back(id);}
        ok(s.get()=='\t'&&bool(getline(s,q.text)),"missing prompt");
        for(size_t i=0;(i=q.text.find("\\n",i))!=string::npos;i++)q.text.replace(i,2,"\n");
        ok(q.name=="logic"||q.name=="copy","unknown case");cases.push_back(q);
    }
    ok(cases.size()==2&&!ifstream(argv[3]).good(),"cases missing or output exists");
    ofstream out;out.exceptions(ios::badbit|ios::failbit);out.open(argv[3]);out<<setprecision(10);
    auto start=Timer::now();llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mtp=true;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    auto *m=model.get();ok(m&&llama_model_n_layer_nextn(m)==1,"model mismatch");
    double load=elapsed(start);
    int V=llama_vocab_n_tokens(llama_model_get_vocab(m));
    for(auto &q:cases){
        ok(q.other>=0&&q.other<V,"other out of range");
        for(auto id:q.ids)ok(id>=0&&id<V,"token out of range");
    }
    vector<Pair> base(2),serial(2),fut(2);
    for(string mode:{"original","serial3","serial3_nextn","futureA","futureB","bulk4","final4","bulk4_rs0","bulk2"}){
        const bool rs=mode!="original"&&mode!="bulk4_rs0";
        const bool next=mode!="original"&&mode!="serial3"&&mode!="bulk4_rs0";
        if(elapsed(start)>=wall){cerr<<"soft budget reached\n";return 3;}
        auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=256;
        cp.n_threads=cp.n_threads_batch=threads;cp.type_k=cp.type_v=GGML_TYPE_Q4_0;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.n_rs_seq=rs?3:0;
        ctx_ptr t(llama_init_from_model(m,cp),llama_free);
        ok(t&&llama_n_rs_seq(t.get())==cp.n_rs_seq,"rs init");
        if(next)llama_set_embeddings_nextn(t.get(),true,false);
        for(size_t i=0;i<cases.size();i++){
            if(elapsed(start)>=wall){cerr<<"soft budget reached\n";return 3;}
            auto &q=cases[i];Pair p=replay(t.get(),q,mode,V);
            if(mode=="original")base[i]=p;
            if(mode=="serial3_nextn")serial[i]=p;
            if(mode=="futureA")fut[i]=p;
            out<<"{\"case\":\""<<q.name<<"\",\"mode\":\""<<mode<<"\",\"index\":"<<q.idx
               <<",\"rollback\":"<<cp.n_rs_seq<<",\"nextn\":"<<next<<",\"threads\":"<<threads
               <<",\"load_s\":"<<load<<",\"elapsed_s\":"<<elapsed(start)<<",\"vocab\":"<<V<<",\"focus\":";
            stats(out,p.focus,base[i].focus,serial[i].focus,fut[i].focus,q.ids[q.idx],q.other);
            out<<",\"after\":";stats(out,p.after,base[i].after,serial[i].after,fut[i].after,q.ids[q.idx+1],-1);
            out<<"}"<<endl;
        }
    }
    return 0;
}
int main(int argc,char **argv){
    try{int rc=run(argc,argv);llama_backend_free();return rc;}
    catch(const exception &e){cerr<<"drift_probe: "<<e.what()<<"\n";return 1;}
}
