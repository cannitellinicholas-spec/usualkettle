#pragma once
#include "ggml-backend.h"
#include "gates.h"
#include <cstring>
#include <string>

// CPU-only KAT-Coder M06. The hook runs after the top-8 probabilities were
// gathered, before weight renormalization and the expert matmuls. M06's CPU
// MUL_MAT_ID explicitly skips -1 rows and zeroes their results.
struct Intercept {
    gates::Policy policy=gates::Policy::control;
    gates::Stats stats;
    int width=0, next=0;
    std::string error;
    void start(int n) { width=n; next=0; }
    void finish(int expected) {
        width=0;
        if(!error.empty()) throw std::runtime_error(error);
        if(next!=expected) throw std::runtime_error("router layer count "+std::to_string(next)+" vs "+std::to_string(expected));
    }
    static bool eval(ggml_tensor *w, bool ask, void *ctx) {
        auto &self=*static_cast<Intercept *>(ctx);
        constexpr char prefix[]="ffn_moe_weights-";
        const auto *name=ggml_get_name(w);
        if(ask) return self.width && w->op==GGML_OP_GET_ROWS && std::strncmp(name,prefix,sizeof(prefix)-1)==0;
        if(!self.error.empty()) return true;
        try {
            int n=self.width;
            auto *idx=w->src[1];
            if(std::string(name)!=prefix+std::to_string(self.next)||
               n<1||n>gates::B||w->op!=GGML_OP_GET_ROWS||w->type!=GGML_TYPE_F32||
               w->ne[0]!=1||w->ne[1]!=gates::K||w->ne[2]!=n||w->ne[3]!=1||w->nb[1]!=sizeof(float)||
               !idx||idx->type!=GGML_TYPE_I32||idx->ne[0]!=gates::K||idx->ne[1]!=n||
               idx->ne[2]!=1||idx->ne[3]!=1||idx->nb[0]!=sizeof(int32_t)||
               !w->buffer||!idx->buffer||!ggml_backend_buffer_is_host(w->buffer)||
               !ggml_backend_buffer_is_host(idx->buffer))
                throw std::runtime_error("unexpected CPU router geometry/layer order");
            gates::Block b;
            for(int i=0;i<n;i++) {
                ggml_backend_tensor_get(idx,b.ids[i],i*idx->nb[1],sizeof(b.ids[i]));
                ggml_backend_tensor_get(w,b.raw[i],i*w->nb[2],sizeof(b.raw[i]));
            }
            ++self.next;
            const int old=self.stats.skipped;
            b.apply(n,self.policy,self.stats);
            if(self.stats.skipped>old) for(int i=0;i<n;i++) {
                ggml_backend_tensor_set(w,b.raw[i],i*w->nb[2],sizeof(b.raw[i]));
                ggml_backend_tensor_set(idx,b.ids[i],i*idx->nb[1],sizeof(b.ids[i]));
            }
        } catch(const std::exception &e) {
            self.error=std::string(e.what())+" at "+name;
        }
        return true;
    }
};
