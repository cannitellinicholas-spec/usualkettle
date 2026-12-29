// Run inside a temporary directory. No actual model required.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "repack.h"
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>

int main(int argc, char **argv) {
    const std::string shape=argc>2?argv[2]:"small";
    const int k=shape=="up"?2048:shape=="down"?512:256;
    const int n=shape=="up"?512:shape=="down"?2048:152;
    constexpr int e=256,selected=8;
    ggml_set_abort_callback([](const char * err){ fprintf(stderr,"guard: %s\n",err); std::_Exit(78); });
    auto * raw=ggml_init({(shape=="small"?32UL:192UL)<<20,nullptr,false});
    auto * pack=ggml_init({1UL<<20,nullptr,true});
    const char * name=shape=="up"?"blk.3.ffn_up_exps.weight":shape=="small"?"blk.3.ffn_gate_exps.weight":"blk.3.ffn_down_exps.weight";
    auto * q=ggml_new_tensor_3d(raw,GGML_TYPE_KQ3S_64,k,n,e);
    auto * x=ggml_new_tensor_3d(raw,GGML_TYPE_KLAT_E8_128,k,n,e);
    ggml_set_name(x,name);
    std::mt19937 gen(49399);
    for (auto * t:{q,x}) {
        auto * p=(uint8_t *)t->data;
        for (size_t b=0;b<ggml_nbytes(t);b+=t->nb[0]) {
            p[b]=uint8_t(gen()); p[b+1]=0x23;
            for (size_t j=2;j<t->nb[0];++j) { p[b+j]=uint8_t(gen()); }
        }
    }
    auto * donor=gguf_init_empty();
    gguf_add_tensor(donor,x);
    GGML_ASSERT(gguf_write_to_file(donor,"test.e8",false));
    const size_t length=std::ifstream("test.e8",std::ios::binary|std::ios::ate).tellg();
    const size_t off=gguf_get_meta_size(donor);
    const std::string mode=argc>1?argv[1]:"normal";
    {
        std::ofstream fp("test.map");
        fp<<"UK126v1 "<<length+(mode=="length")<<"\n"<<(mode=="name"?"blk.81.ffn_down_exps.weight":name)<<" "<<(k+(mode=="shape"?128:0))<<" "<<n<<" "<<e<<" "<<off+(mode=="offset");
        if (mode=="only_cold") { fp<<" 128"; }
        else if(mode=="all") { for(int j=0;j<256;j++) fp<<" "<<j; }
        else if(mode!="empty") { for (int j=1;j<256;j+=2) { fp<<" "<<j; } }
        if (mode=="negative") { fp<<" -1"; }
        if (mode=="junk") { fp<<" 19bad"; }
        if (mode=="bad_id") { fp<<" 256"; }
        if (mode=="dup") { fp<<" 3"; }
        fp<<"\n";
    }
    gguf_free(donor);
    const bool pure=mode=="pure";
    if (pure) {
        unsetenv("KETTLE_UK126_MAP"); unsetenv("KETTLE_UK126_E8");
    } else {
        setenv("KETTLE_UK126_MAP","test.map",1);
        setenv("KETTLE_UK126_E8","test.e8",1);
    }
    if (mode=="wht") setenv("KETTLE_KQ3S_WHT","1",1);
    ggml_cpu_init();
    auto * a=ggml_dup_tensor(pack,q);ggml_set_name(a,"cold_ref");
    auto * b=ggml_dup_tensor(pack,x);ggml_set_name(b,"hot_ref");
    auto * mix=ggml_dup_tensor(pack,q);ggml_set_name(mix,name);
    auto buf=ggml_backend_alloc_ctx_tensors_from_buft(pack,ggml_backend_cpu_repack_buffer_type());
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(a,q->data,0,ggml_nbytes(q));
    ggml_backend_tensor_set(b,x->data,0,ggml_nbytes(x));
    ggml_backend_tensor_set(mix,q->data,0,ggml_nbytes(q));
    const bool bp=mix->extra!=a->extra;
    if (getenv("EXPECT_BP")) GGML_ASSERT(bp==(atoi(getenv("EXPECT_BP"))!=0));
    fprintf(stderr,"[oracle] mode=%s shape=%s bp=%d\n",mode.c_str(),shape.c_str(),int(bp));
    int ncases=0,values=0,bad=0;
    float maxerr=0;
    for (int threads : {1,3,4}) {
        for (int rows : {1,2,selected}) {
            for (int batch : {1,2,3,4,5,6,7,8,11,17}) {
                if (shape!="small" && batch!=1 && batch!=3 && batch!=8 && batch!=17) continue;
                auto * c=ggml_init({18UL<<20,nullptr,false});
                auto * act=ggml_new_tensor_3d(c,GGML_TYPE_F32,k,rows,batch);
                for (int64_t i=0;i<ggml_nelements(act);++i) {
                    ((float *)act->data)[i]=(int(gen()%2001)-1000)/1000.f;
                }
                auto * ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,selected,batch);
                for (int t=0;t<batch;t++) for (int i=0;i<selected;i++) {
                    int id=(i>=4 && i<6)?(i+2*t):i;
                    if (i==6) id=254;
                    if (i==7) id=(t==2?-1:255);
                    ((int *)ids->data)[t*selected+i]=id;
                }
                auto * graph=ggml_new_graph_custom(c,32,false);
                auto * cold=ggml_mul_mat_id(c,a,act,ids);
                auto * hot=ggml_mul_mat_id(c,b,act,ids);
                auto * out=ggml_mul_mat_id(c,mix,act,ids);
                for (auto * t:{cold,hot,out}) {
                    memset(t->data,0xff,ggml_nbytes(t));
                    ggml_build_forward_expand(graph,t);
                }
                GGML_ASSERT(ggml_graph_compute_with_ctx(c,graph,threads)==GGML_STATUS_SUCCESS);
                for (int j=0;j<batch*selected*n;++j) {
                    int id=((int *)ids->data)[j/n];
                    float actual=((float *)out->data)[j];
                    float expect=id==-1?0.f:((mode=="all" || (!pure && mode!="only_cold" && id%2))?((float *)hot->data)[j]:((float *)cold->data)[j]);
                    const float err=std::fabs(actual-expect);
                    if (memcmp(&actual,&expect,sizeof(actual)) || !std::isfinite(actual) || !std::isfinite(expect)) {
                        if (bad++<4) fprintf(stderr,"mismatch %d t=%d r=%d b=%d id=%d idx=%d got=%g expected=%g\n",ncases,threads,rows,batch,id,j,actual,expect);
                        maxerr=std::max(maxerr,err);
                    }
                    ++values;
                }
                ++ncases;
                ggml_free(c);
            }
        }
    }
    printf("{\"cases\":%d,\"values\":%d,\"mismatches\":%d,\"max_error\":%.9g}\n",ncases,values,bad,maxerr);
    ggml_backend_buffer_free(buf);
    ggml_free(pack);ggml_free(raw);
    return bad?1:0;
}
