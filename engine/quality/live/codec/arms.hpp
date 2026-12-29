#pragma once
#include "study.hpp"

namespace uk {
static const std::vector<std::string> more={
    "005","011","013","014","017","018","023","024","025","026","027","028","031a","031b","032",
    "035","036","036rot","037","042","043","044","038","045","046freq","046grad","127freq","127reverse","139"
};
struct Study {
    Fit fit;
    Experts fixed,base2,base3,base4;
    std::string allocation;
    void prepare(const Experts &apex) {
        for(auto &it:apex){
            int e=it.first;
            auto &x=it.second;
            if(base2.empty() || base2.count(e)==0)base2[e]=native(x,GGML_TYPE_KLAT_E8_128);
            if(base3.empty() || base3.count(e)==0)base3[e]=native(x,GGML_TYPE_KLAT_E8_64);
        }
    }
    // Explicitly optimize measured gated output errors, not model gradients.
    // Integer cost units are eighths of one bit per weight.
    double allocate(Hook &hook,const Experts &apex,const std::string &arm) {
        prepare(apex);
        std::vector<int> order(std::begin(selected),std::end(selected));
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return fit.at(a).size()>fit.at(b).size();});
        if(arm=="046grad") {
            std::map<int,double> sensitivity;
            for(int e:order) {
                const auto &x=apex.at(e),&a=base2.at(e),&b=fixed.at(e);
                double gain=0;
                for(auto &s:fit.at(e))for(size_t i=0;i<x.size();i+=K) {
                    float err=0,step=0;
                    for(int j=0;j<K;j++) {
                        err+=(x[i+j]-a[i+j])*s.x[j];step+=(b[i+j]-a[i+j])*s.x[j];
                    }
                    gain+=2.*err*step*s.gate*s.gate;
                }
                sensitivity[e]=gain;
            }
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return sensitivity[a]>sensitivity[b];});
        }
        if(arm=="127reverse")std::reverse(order.begin(),order.end());
        std::map<int,int> plan;
        if(arm=="045"||arm=="038") {
            const int budget=(arm=="045"?136:172);
            std::vector<int> allowed=arm=="045"?std::vector<int>{0,17,26}:std::vector<int>{14,17,18,26};
            Codebook d4;
            if(arm=="038") d4.build("026",apex);
            using Path=std::pair<double,std::map<int,int>>;
            std::map<int,Path> routes{{0,{0,{}}}};
            for(int e:order) {
                const auto &x=apex.at(e);
                std::map<int,Path> next;
                if(arm=="038")base4[e]=d4.decode(d4.encode(x));
                for(int bits:allowed) {
                    const Row zeros(bits==0?x.size():0);
                    const auto &w=bits==0?zeros:(bits==14?base4.at(e):bits==17?base2.at(e):bits==18?base3.at(e):fixed.at(e));
                    double cost=loss(x,w,fit.at(e));
                    for(auto &r:routes) {
                        int size=r.first+bits;
                        if(size>budget)continue;
                        double total=cost+r.second.first;
                        if(!next.count(size) || next.at(size).first>total) {
                            auto path=r.second.second;path[e]=bits;
                            next[size]={total,path};
                        }
                    }
                }
                routes=std::move(next);
            }
            require(!routes.empty(),"infeasible budget");
            auto best=std::min_element(routes.begin(),routes.end(),[](auto &a,auto &b){return a.second.first<b.second.first;});
            plan=best->second.second;
        } else {
            bool third=arm=="127freq"||arm=="127reverse";
            for(size_t j=0;j<order.size();j++)plan[order[j]]=third?(j<3?26:(j<5?18:17)):(j<4?26:17);
        }
        int bits=0;
        for(auto &it:plan) {
            int e=it.first,b=it.second;
            allocation+=(allocation.empty()?"":",")+std::to_string(e)+"="+std::to_string(b);
            if(b==0)hook.weights[e]=Row(K*N);
            else hook.weights[e]=(b==14?base4:b==17?base2:b==18?base3:fixed).at(e);
            bits+=b;
        }
        base4.clear();
        return double(bits)/(8*plan.size());
    }
    double arm(Hook &hook,const Experts &apex,const std::string &name) {
        allocation.clear();
        if(name=="038"||name=="045"||name.substr(0,3)=="046"||name.substr(0,3)=="127")
            return allocate(hook,apex,name);
        if(name=="139") {
            prepare(apex);
            hook.low=base2;hook.weights=fixed;
            return 3.25+2.125; // Both representations must be resident.
        }
        bool sparse_arm=name=="031a"||name=="031b";
        bool vq=(name>="023" && name<="028")||name=="032"||sparse_arm;
        Codebook book;
        if(vq)book.build(sparse_arm?"026":name,apex);
        double bpw=3.25;
        for(auto &it:apex) {
            int e=it.first;
            const auto &x=it.second;
            auto &y=hook.weights[e];
            auto &a=fit.at(e);
            if(vq) {
                auto p=book.encode(x);y=book.decode(p);
                bpw=8.*(p.size()+double(book.overhead)/apex.size())/x.size();
                if(sparse_arm) {
                    int n=name=="031a"?3:5;
                    y=sparse(x,std::move(y),features(a),n);
                    bpw+=8.*(K/8+n*(N+2))/x.size();
                }
            }
            else if(name=="005") y=native(x,GGML_TYPE_KQ3S_64);
            else if(name=="011"){y=native(x,GGML_TYPE_KQ2_128S);bpw=2.125;}
            else if(name=="014"){y=native(x,GGML_TYPE_KQ2_64S);bpw=2.25;}
            else if(name=="017"){y=native(x,GGML_TYPE_KLAT_E8_128);bpw=2.125;}
            else if(name=="018"){y=native(x,GGML_TYPE_KLAT_E8_64);bpw=2.25;}
            else if(name=="036")y=native(x,GGML_TYPE_KQ3S_64,features(a));
            else if(name=="013"||name=="035"||name=="036rot"||name=="037") {
                y=transformed(x,a,name);
                if(name=="013")bpw=2.125;
                if(name=="037")bpw=3.25+16./N;
            }
            else if(name=="042"){
                Format q4{"042",LEVELS,4,64,{1,3,5,7,9,11,13,15}};
                y=decode(q4,encode(q4,x));bpw=4.25;
            }
            else if(name=="043"){y=rank_fit(x,fixed.at(e),16);bpw=3.25+256.*(1./N+1./K);}
            else if(name=="044")y=round_fit(x,fixed.at(e),a);
            else throw std::runtime_error("unknown extension arm: "+name);
            require(y.size()==x.size(),"bad candidate size");
            for(auto z:y)require(std::isfinite(z),"nonfinite candidate");
        }
        return bpw;
    }
};
}
