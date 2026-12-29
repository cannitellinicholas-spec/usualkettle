#pragma once
#include "codec.hpp"
#include "ggml.h"
#include <map>

namespace uk {
constexpr int K=512, N=2048, E=256, TOP=8;
constexpr const char *weight_name="blk.3.ffn_down_exps.weight";
// First eight by fit frequency in r01/fixed.routes.csv at layer 3, ties by first occurrence.
constexpr int selected[]={199,149,113,218,201,88,93,136};
using Experts=std::map<int,std::vector<float>>;

struct Activation {
    std::array<float,K> x;
    float gate;
};
using Fit=std::map<int,std::vector<Activation>>;

struct Hook {
    Experts weights;
    bool stock=false;
    Fit *capture=nullptr;
    Experts low;
    std::vector<float> gates;
    int low_hits=0;
    void remember(ggml_tensor *g) {
        // Qwen35MoE uses softmax before top-k. Re-normalize its chosen gate masses.
        require(g->type==GGML_TYPE_F32 && g->ne[0]==1 && g->ne[1]==TOP && g->ne[2]>0 &&
                g->ne[3]==1 && g->data && gates.empty(),"unexpected MoE gate tensor");
        gates.resize(g->ne[2]*TOP);
        for(int t=0;t<g->ne[2];t++) {
            double sum=0;
            for(int i=0;i<TOP;i++) {
                float gate;
                std::memcpy(&gate,static_cast<const char*>(g->data)+t*g->nb[2]+i*g->nb[1],4);
                require(std::isfinite(gate) && gate>=0 && gate<=1,"invalid MoE gate");
                sum+=gate; gates[t*TOP+i]=gate;
            }
            require(sum>0,"bad gate sum");
            for(int i=0;i<TOP;i++) gates[t*TOP+i]/=sum;
        }
    }
    std::string error;
    std::vector<int> route_counts;
    int calls=0, positions=0, touched=0, hits=0;
    double squared_delta=0, squared_stock=0;
    // CPU graph only, after the scheduler's sync, before routing and residual addition.
    // Reading src[1] here requires a non-inplace mul_mat_id. Check all operand shapes.
    void replace(ggml_tensor *out) {
        require(out->op==GGML_OP_MUL_MAT_ID && out->type==GGML_TYPE_F32 &&
                out->ne[0]==N && out->ne[1]==TOP && out->ne[2]>0 && out->ne[3]==1 &&
                out->nb[0]==4 && out->nb[1]>=4*N && out->nb[2]>=TOP*out->nb[1] && out->data,
                "unexpected MoE output");
        const auto *w=out->src[0], *x=out->src[1], *ids=out->src[2];
        require(w && !std::strcmp(w->name,weight_name) && w->type==GGML_TYPE_KQ3S_64 &&
                w->ne[0]==K && w->ne[1]==N && w->ne[2]==E && w->ne[3]==1 &&
                !out->src[3] && !out->src[4],"wrong source tensor or extra scales");
        require(x && x->type==GGML_TYPE_F32 && x->ne[0]==K && x->ne[1]==TOP &&
                x->ne[2]==out->ne[2] && x->ne[3]==1 && x->nb[0]==4 && x->data &&
                x->data!=out->data,"unexpected down activations");
        require(ids && ids->type==GGML_TYPE_I32 && ids->ne[0]==TOP && ids->ne[1]==out->ne[2] &&
                ids->ne[2]==1 && ids->ne[3]==1 && ids->nb[0]==4 && ids->data,"unexpected routing");
        if(capture || !low.empty()) require(int(gates.size())==out->ne[2]*TOP,"gate shape mismatch");
        calls++;
        for(int t=0;t<out->ne[2];t++) {
            bool any=false,seen[E]={};
            positions++; route_counts.push_back(0);
            for(int i=0;i<TOP;i++) {
                int32_t e;
                std::memcpy(&e,static_cast<const char*>(ids->data)+t*ids->nb[1]+i*ids->nb[0],4);
                require(e>=0 && e<E && !seen[e],"invalid expert id");
                seen[e]=true;
                auto it=weights.find(e);
                if(it==weights.end()) continue;
                any=true; hits++; route_counts.back()++;

                auto a=reinterpret_cast<const float*>(static_cast<const char*>(x->data)+i*x->nb[1]+t*x->nb[2]);
                if(capture) {
                    Activation sample;
                    std::copy_n(a,K,sample.x.begin());
                    sample.gate=gates[t*TOP+i];
                    (*capture)[e].push_back(sample);
                }
                if(stock) continue;
                const bool lower=!low.empty() && gates[t*TOP+i] < 1.f/TOP;
                low_hits+=lower;
                const auto &matrix=lower?low.at(e):it->second;
                require(matrix.size()==N*K,"missing replacement weights");
                auto y=reinterpret_cast<float*>(static_cast<char*>(out->data)+i*out->nb[1]+t*out->nb[2]);
                for(int r=0;r<N;r++) {
                    auto row=matrix.data()+K*r;
                    float v=0;
                    for(int j=0;j<K;j++) v+=a[j]*row[j];
                    require(std::isfinite(v) && std::isfinite(y[r]),"bad expert output");
                    double delta=double(v)-y[r];
                    squared_delta+=delta*delta; squared_stock+=double(y[r])*y[r];
                    y[r]=v;
                }
            }
            touched+=any;
        }
        gates.clear();
    }
    static bool callback(ggml_tensor *out, bool ask, void *arg) {
        auto &hook=*static_cast<Hook*>(arg);
        bool is_gate=(hook.capture || !hook.low.empty()) && !std::strcmp(out->name,"ffn_moe_weights-3");
        if(ask) return is_gate || !std::strcmp(out->name,"ffn_moe_down-3");
        if(hook.error.empty()) {
            try { if(is_gate) hook.remember(out); else hook.replace(out); } catch(const std::exception &e) {hook.error=e.what();}
        }
        return true;
    }
};
}
