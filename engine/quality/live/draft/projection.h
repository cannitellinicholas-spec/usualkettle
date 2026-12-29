#pragma once
#include "ggml-backend.h"
#include "gguf.h"
#include "fit.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace draft {
constexpr int vocab=248320, dim=2048;
inline void check(bool ok,const std::string &msg) {if(!ok) throw std::runtime_error(msg);}
inline std::vector<int> choose(int n) {
    check(n==16384||n==32768||n==vocab,"bad shortlist");
    std::vector<int> order;
    std::vector<bool> seen(vocab);
    if(n!=vocab) for(int token:fit_order) {
        check(token>=0&&token<vocab&&!seen[token],"bad fit token");
        order.push_back(token);seen[token]=true;
    }
    for(int i=0;i<vocab && int(order.size())<n;i++) if(!seen[i]) order.push_back(i);
    // Sort physical rows by source offset, retaining the same set as d2t.
    std::sort(order.begin(),order.end());
    return order;
}
inline void scatter(float *logits,const std::vector<int>&order) {
    // Move expanded rows in reverse to avoid clobbering compact values.
    int end=vocab;
    for(int i=int(order.size())-1;i>=0;i--) {
        const int pos=order[i];
        std::fill(logits+pos+1,logits+end,-std::numeric_limits<float>::infinity());
        logits[pos]=logits[i];
        end=pos;
    }
    std::fill(logits,logits+end,-std::numeric_limits<float>::infinity());
}

// Dedicated CPU tensor for MTP only. Read original GGUF bytes from disk because
// the shared model's in-memory output.weight can use an 8-row interleave.
struct Projection {
    using Context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
    Context storage{nullptr,ggml_free};
    ggml_tensor *matrix=nullptr;
    std::vector<int> order;
    int64_t bytes=0;
    std::string error;
    bool drafting=false;
    bool measure_confidence=false;
    double probability[8]={};
    int calls=0, steps=0;
    ggml_tensor *inflight=nullptr,*original=nullptr;
    int64_t original_ne=0;
    void prepare(const char *path,int count,bool q4) {
        order=choose(count);
        const ggml_type format=q4?GGML_TYPE_Q4_0:GGML_TYPE_Q6_K;
        const auto before=ggml_row_size(GGML_TYPE_Q6_K,dim);
        const auto after=ggml_row_size(format,dim);
        ggml_context *tensors=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf(gguf_init_from_file(path,{true,&tensors}),gguf_free);
        Context owner(tensors,ggml_free);
        check(gguf&&owner,"GGUF metadata");
        const int64_t id=gguf_find_tensor(gguf.get(),"output.weight");
        auto *head=ggml_get_tensor(owner.get(),"output.weight");
        check(id>=0&&head&&head->ne[0]==dim&&head->ne[1]==vocab&&head->type==GGML_TYPE_Q6_K&&
              gguf_get_tensor_size(gguf.get(),id)==before*vocab,"expected Q6_K KAT output.weight");
        check(gguf_find_tensor(gguf.get(),"blk.40.nextn.shared_head_head.weight")<0,"unexpected separate draft head");
        const auto offset=gguf_get_data_offset(gguf.get())+gguf_get_tensor_offset(gguf.get(),id);
        const size_t size=after*order.size();
        storage.reset(ggml_init({size+1024*1024,nullptr,false}));
        check(bool(storage),"draft matrix allocation");
        matrix=ggml_new_tensor_2d(storage.get(),format,dim,count);
        check(matrix&&ggml_nbytes(matrix)==size&&matrix->data,"draft matrix size");
        ggml_set_name(matrix,"experiment_mtp_weight");
        bytes=size;
        const auto unpack=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
        check(unpack,"no q6_k unpacker");
        std::ifstream f(path,std::ios::binary); f.exceptions(std::ios::badbit|std::ios::failbit);
        std::vector<float> buf(dim);
        std::vector<unsigned char> row(before);
        for(int j=0;j<count;j++) {
            if(!j||order[j]!=order[j-1]+1) f.seekg(offset+before*order[j]);
            auto *dst=static_cast<char*>(matrix->data)+after*j;
            if(!q4) {
                f.read(dst,before);
            } else {
                f.read(reinterpret_cast<char*>(row.data()),before);
                unpack(row.data(),buf.data(),dim);
                check(ggml_quantize_chunk(format,buf.data(),dst,0,1,dim,nullptr)==after,"bad Q4_0 row size");
            }
        }
    }
    void begin() {drafting=true;steps=0;}
    void finish() {
        drafting=false;
        check(error.empty(),error);
        check(!inflight,"missing projection completion");
    }
    // M06 CPU scheduler calls ask before constructing the graph slice and
    // synchronizes before delivery. Scope the swap to this single projection.
    // The model's tensor and the target context are never changed.
    static bool eval(ggml_tensor *out, bool ask, void *ctx) {
        auto &self=*static_cast<Projection*>(ctx);
        if(!self.drafting || std::strcmp(ggml_get_name(out),"result_output")!=0) return false;
        try {
            if(ask) {
                if(!self.error.empty()) return false;
                auto *src=out->src[0];
                check(!self.inflight&&out->op==GGML_OP_MUL_MAT&&out->type==GGML_TYPE_F32&&
                      out->ne[0]==vocab&&out->ne[1]==1&&out->ne[2]==1&&out->ne[3]==1&&
                      out->nb[0]==sizeof(float)&&out->buffer&&ggml_backend_buffer_is_host(out->buffer)&&
                      src&&src->ne[0]==dim&&src->ne[1]==vocab&&src->type==GGML_TYPE_Q6_K&&
                      !out->src[2]&&!out->src[3],"unexpected single-row MTP projection");
                self.inflight=out;
                self.original=src;
                self.original_ne=out->ne[0];
                if(self.matrix) {
                    out->src[0]=self.matrix;
                    out->ne[0]=self.matrix->ne[1];
                }
                return true;
            }
            check(self.inflight==out,"unpaired MTP head callback");
            out->src[0]=self.original;
            out->ne[0]=self.original_ne;
            self.inflight=nullptr;
            if(self.measure_confidence) {
                check(self.steps<8,"confidence width");
                const auto *p=static_cast<const float*>(out->data);
                const int n=self.matrix?int(self.matrix->ne[1]):vocab;
                const double top=*std::max_element(p,p+n);
                double sum=0;
                for(int j=0;j<n;j++)sum+=std::exp(p[j]-top);
                check(std::isfinite(sum)&&sum>=1,"invalid MTP confidence");
                self.probability[self.steps]=1./sum;
            }
            ++self.calls;++self.steps;
            if(self.matrix&&self.matrix->ne[1]<vocab)
                scatter(static_cast<float*>(out->data),self.order);
        } catch(const std::exception &e) {self.error=e.what();}
        return !ask;
    }
};
}
