#pragma once
#include "hook.hpp"
#include "vector.hpp"
#include <set>

namespace uk {
using Row=std::vector<float>;
inline double dot(const float *a,const float *b,int n) {
    double v=0;
    for(int i=0;i<n;i++) v+=double(a[i])*b[i];
    return v;
}
inline void unit(Row &v) {
    float s=std::sqrt(dot(v.data(),v.data(),int(v.size())));
    require(s>0 && std::isfinite(s),"zero or nonfinite basis vector");
    for(float &a:v)a/=s;
}
#ifdef UK_SAMPLE_ONLY
#include "sample.hpp"
#else
inline Row native(const Row &x,ggml_type t,const Row &importance={}) {
    require(x.size()%K==0 && (importance.empty() || importance.size()==K),"native shape");
    std::vector<uint8_t> bytes(ggml_row_size(t,K)*(x.size()/K));
    size_t n=ggml_quantize_chunk(t,x.data(),bytes.data(),0,x.size()/K,K,importance.empty()?nullptr:importance.data());
    require(n==bytes.size(),"native encode size");
    Row out(x.size());
    auto tr=ggml_get_type_traits(t);
    require(tr && tr->to_float,"no decoder");
    tr->to_float(bytes.data(),out.data(),out.size());
    return out;
}
#endif
inline Row features(const std::vector<Activation> &data) {
    require(!data.empty(),"no calibration routes for expert");
    Row importance(K);
    for(auto &a:data) for(int k=0;k<K;k++) importance[k]+=std::pow(a.gate*a.x[k],2);
    float sum=std::accumulate(importance.begin(),importance.end(),0.f);
    require(sum>0,"all zero features");
    for(float &x:importance)x*=K/sum;
    return importance;
}
// Loss on real routed fit activations, after applying the recorded gate mass.
inline double loss(const Row &x,const Row &y,const std::vector<Activation> &data) {
    double total=0;
    for(size_t i=0;i<x.size();i+=K) for(auto &sample:data) {
        float diff=0;
        for(int j=0;j<K;j++) diff+=(x[i+j]-y[i+j])*sample.x[j];
        total+=double(diff)*diff*sample.gate*sample.gate;
    }
    return total;
}
inline Row sparse(const Row &x,Row y,const Row &importance,int count) {
    int n=x.size()/K;
    std::array<double,K> error{};
    std::array<int,K> order{};
    std::iota(order.begin(),order.end(),0);
    for(size_t i=0;i<x.size();i++) error[i%K]+=double(x[i]-y[i])*(x[i]-y[i])*importance[i%K];
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return error[a]>error[b];});
    std::sort(order.begin(),order.begin()+count);
    std::vector<uint8_t> bytes(K/8+count*(n+2));
    for(int q=0;q<count;q++) {
        int k=order[q];
        put(bytes.data(),1,k,1);
        auto p=bytes.data()+K/8+(n+2)*q;
        float m=0;
        for(int i=0;i<n;i++) m=std::max(m,std::fabs(x[i*K+k]));
        float d=put16(p,m/127);
        for(int i=0;i<n;i++) p[2+i]=uint8_t(127+(d?std::clamp(int(std::lrint(x[i*K+k]/d)),-127,127):0));
    }
    int q=0;
    for(int k=0;k<K;k++) if(get(bytes.data(),1,k)) {
        auto p=bytes.data()+K/8+(n+2)*q++;
        for(int i=0;i<n;i++) y[i*K+k]=(int(p[2+i])-127)*get16(p);
    }
    require(q==count,"outlier count");
    return y;
}
// Fit a rank-r FP16 residual via deterministic power iterations with deflation.
// Folds the resulting sidecar into the assay's F32 weights before its GEMV.
inline Row rank_fit(const Row &x,Row y,int rank) {
    int n=x.size()/K;
    Row residual(x.size());
    for(size_t i=0;i<x.size();i++)residual[i]=x[i]-y[i];
    uint32_t seed=1729;
    for(int t=0;t<rank;t++) {
        Row v(K),u(n);
        for(float &a:v) {seed=seed*1664525+1013904223; a=float(seed>>8)/8388608-1;}
        unit(v);
        for(int iter=0;iter<4;iter++) {
            for(int i=0;i<n;i++) u[i]=dot(residual.data()+i*K,v.data(),K);
            std::fill(v.begin(),v.end(),0);
            for(int i=0;i<n;i++)for(int k=0;k<K;k++)v[k]+=residual[i*K+k]*u[i];
            unit(v);
        }
        for(int i=0;i<n;i++)u[i]=dot(residual.data()+i*K,v.data(),K);
        std::vector<uint8_t> sidecar(2*(n+K));
        for(int i=0;i<n;i++) put16(sidecar.data()+2*i,u[i]);
        for(int k=0;k<K;k++) put16(sidecar.data()+2*(n+k),v[k]);
        for(int i=0;i<n;i++)for(int k=0;k<K;k++){
            float delta=get16(sidecar.data()+2*i)*get16(sidecar.data()+2*(n+k));
            residual[i*K+k]-=delta; y[i*K+k]+=delta;
        }
    }
    return y;
}
// Diagonal damping plus a rank-8 sketch built from actual gate-weighted rows.
// Reassign onto existing KQ3S grids and repack before using the result.
inline Row round_fit(const Row &x,Row y,const std::vector<Activation> &data) {
    std::vector<Row> directions;
    for(auto &s:data) {
        Row a(s.x.begin(),s.x.end());for(auto &z:a) z*=s.gate;
        directions.push_back(a);
    }
    std::stable_sort(directions.begin(),directions.end(),[](auto &a,auto &b){
        return dot(a.data(),a.data(),K)>dot(b.data(),b.data(),K);
    });
    directions.resize(std::min(size_t(8),directions.size()));
    double ridge=0;
    for(auto &d:directions)ridge+=dot(d.data(),d.data(),K);
    ridge*=0.1/K;
    require(ridge>0,"zero curvature");
    for(size_t i=0;i<x.size();i+=K) {
        std::array<double,8> residual{};
        for(size_t j=0;j<directions.size();j++)
            for(int k=0;k<K;k++)residual[j]+=(x[i+k]-y[i+k])*directions[j][k];
        for(int b=0;b<K;b+=64) {
            uint8_t bytes[26]={};
            float d=put16(bytes,peak(y.data()+i+b,64)/3.5f);
            if(!d)continue;
            for(int k=b;k<b+64;k++) {
                double num=ridge*(x[i+k]-y[i+k]),den=ridge;
                for(size_t j=0;j<directions.size();j++){
                    double v=directions[j][k];num+=residual[j]*v;den+=v*v;
                }
                int q=std::clamp(int(std::lrint((y[i+k]+num/den)/d+3.5)),0,7);
                put(bytes+2,2,k-b,q&3);put(bytes+18,1,k-b,q>>2);
                float delta=(q-3.5f)*d-y[i+k];
                for(size_t j=0;j<directions.size();j++)residual[j]-=delta*directions[j][k];
            }
            for(int j=0;j<64;j++)y[i+b+j]=get16(bytes)*(get(bytes+2,2,j)+4*get(bytes+18,1,j)-3.5f);
        }
    }
    return y;
}
inline Row transformed(Row x,std::vector<Activation> data,const std::string &arm) {
    bool snake=arm=="037";
    auto imp=features(data);
    std::array<int,K> order{};std::iota(order.begin(),order.end(),0);
    if(snake) {
        auto indices=order;
        std::stable_sort(indices.begin(),indices.end(),[&](int a,int b){return imp[a]>imp[b];});
        for(int i=0;i<K;i++) {
            int r=i%64,c=i/64;
            order[i]=indices[r*(K/64)+(r%2 ? K/64-1-c:c)];
        }
    }
    auto apply=[&](float *v) {
        std::array<float,K> tmp{};
        for(int j=0;j<K;j++)tmp[j]=v[order[j]];
        for(int j=0;j<K;j+=64)rotation(tmp.data()+j,false);
        std::copy(tmp.begin(),tmp.end(),v);
    };
    for(size_t i=0;i<x.size();i+=K)apply(x.data()+i);
    for(auto &sample:data)apply(sample.x.data());
    auto y=native(x,arm=="013"?GGML_TYPE_KQ2_128S:GGML_TYPE_KQ3S_64,
                  arm=="036rot"||snake?features(data):Row{});
    rotate(y,true);
    for(size_t i=0;i<x.size();i+=K)for(int j=0;j<K;j++)x[i+order[j]]=y[i+j];
    return x;
}
}
