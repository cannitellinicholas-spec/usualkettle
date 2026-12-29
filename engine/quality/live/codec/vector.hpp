#pragma once
#include "codec.hpp"
#include <numeric>
#include <tuple>

namespace uk {
// Signed orthonormal WHT-64 from KQ3S_64. The transform is applied out of
// place here, so no process-global runtime toggle can affect the base model.
inline void rotation(float *x, bool inverse) {
    constexpr int signs[64]={
        1,-1,-1,1,-1,1,1,-1, -1,-1,1,1,1,-1,-1,1, 1,1,-1,-1,-1,1,-1,1, -1,1,1,-1,1,-1,1,-1,
        -1,1,-1,-1,1,-1,1,1, 1,-1,1,-1,-1,1,1,-1, -1,-1,1,1,-1,1,-1,1, 1,1,-1,-1,1,-1,-1,1};
    if(!inverse) for(int i=0;i<64;i++) x[i]*=signs[i]*.125f;
    for(int h=1;h<64;h*=2) for(int i=0;i<64;i+=2*h) for(int j=0;j<h;j++) {
        float a=x[i+j], b=x[i+j+h];
        x[i+j]=a+b; x[i+j+h]=a-b;
    }
    if(inverse) for(int i=0;i<64;i++) x[i]*=signs[i]*.125f;
}
inline void rotate(std::vector<float> &x, bool inverse) {
    require(x.size()%64==0,"rotation shape");
    for(size_t i=0;i<x.size();i+=64) rotation(x.data()+i,inverse);
}
inline float rms(const float *x,int n) {
    double s=0;
    for(int i=0;i<n;i++) s+=double(x[i])*x[i];
    return std::sqrt(s/n);
}
struct Codebook {
    using V=std::array<float,4>;
    int dim=0, bits=0, stages=1, group=0;
    std::vector<V> dict[2];
    size_t overhead=0;
    std::string arm;
    int bytes() const { return 2+bits*stages*group/(8*dim); }
    int nearest(const V &v, int stage) const {
        float best=INFINITY;
        int k=-1;
        auto &book=dict[stage];
        for(int i=0;i<int(book.size());i++) {
            const auto &c=book[i];
            float a=v[0]-c[0],b=v[1]-c[1],d=v[2]-c[2],e=v[3]-c[3];
            float cost=(a*a+b*b)+(d*d+e*e);
            if(cost<best){best=cost;k=i;}
        }
        require(k>=0,"no nearest centroid");
        return k;
    }
    void lattice() {
        std::vector<std::pair<int,V>> shell;
        auto add=[&](int i,int j,int k,int l) {
            int first=i?i:(j?j:(k?k:l));
            if(first>0) shell.push_back({i*i+j*j+k*k+l*l,V{float(i),float(j),float(k),float(l)}});
        };
        for(int i=-6;i<=6;i++) for(int j=-6;j<=6;j++) {
            if(dim==2) add(30*i+15*j,26*j,0,0);
            else for(int k=-6;k<=6;k++) for(int l=-6;l<=6;l++) if((i+j+k+l)%2==0) add(i,j,k,l);
        }
        std::stable_sort(shell.begin(),shell.end(),[](auto &a,auto &b){return a.first<b.first;});
        int half=1<<(bits-1);
        require(int(shell.size())>=half,"missing shell");
        float mean=0;
        for(int i=0;i<half;i++) mean+=shell[i].first;
        float gain=std::sqrt(float(half*dim)/mean);
        for(int sign:{1,-1}) for(int i=0;i<half;i++) {
            auto v=shell[i].second;
            for(float &x:v)x*=sign*gain;
            dict[0].push_back(v);
        }
    }
    // Fit once on the same weights being compressed, independent of text.
    // Reserve a fixed number of evenly sampled groups per expert.
    template<class Map>
    void build(const std::string &name,const Map &weights) {
        arm=name;
        dim=(arm=="024"||arm=="027"||arm=="032")?2:4;
        bits=(arm=="023"||arm=="032")?4:(arm=="024"||arm=="027")?5:arm=="026"?6:8;
        group=(arm=="025"||arm=="028")?128:arm=="027"?256:arm=="023"?32:64;
        stages=arm=="023"?2:1;
        if(arm=="025"||arm=="026"||arm=="027") {lattice();return;}
        std::vector<V> examples;
        for(auto &entry:weights) {
            auto &x=entry.second;
            require(x.size()>=512*128 && x.size()%128==0,"small codebook training set");
            for(int b=0;b<256;b++) {
                size_t idx=(b*(x.size()/128)/256)*128;
                float row[128];std::copy_n(x.data()+idx,128,row);
                rotation(row,false); rotation(row+64,false);
                for(int i=0;i<128;i+=group) {
                    float d=rms(row+i,group);
                    if(!d)continue;
                    for(int j=0;j<group;j+=dim) {
                        V v={};
                        for(int k=0;k<dim;k++) v[k]=row[i+j+k]/d;
                        examples.push_back(v);
                    }
                }
            }
        }
        int n=1<<bits;
        require(int(examples.size())>=n,"empty VQ set");
        for(int s=0;s<stages;s++) {
            auto &centers=dict[s];
            for(int j=0;j<n;j++) centers.push_back(examples[examples.size()*j/n]);
            for(int step=0;step<8;step++) {
                std::vector<V> sums(n);
                std::vector<int> count(n);
                for(auto &v:examples) {
                    int q=nearest(v,s);count[q]++;
                    for(int j=0;j<dim;j++) sums[q][j]+=v[j];
                }
                for(int q=0;q<n;q++) if(count[q])
                    for(int j=0;j<dim;j++) centers[q][j]=sums[q][j]/count[q];
            }
            if(arm=="028") {
                float a=0;
                for(auto &c:centers) a=std::max(a,peak(c.data(),dim));
                require(a>0,"degenerate VQ");
                std::array<int8_t,1024> physical{};
                for(int j=0;j<n;j++) for(int i=0;i<dim;i++)
                    physical[j*dim+i]=int8_t(std::lrint(127*centers[j][i]/a));
                for(int j=0;j<n;j++) for(int i=0;i<dim;i++) centers[j][i]=physical[j*dim+i]*(a/127);
                overhead+=physical.size()+sizeof(float);
            } else {
                uint8_t buf[2];
                for(auto &c:centers) for(int j=0;j<dim;j++) c[j]=put16(buf,c[j]);
                overhead+=n*dim*2;
            }
            if(s+1<stages) for(auto &v:examples) {
                auto &c=centers[nearest(v,s)];
                for(int j=0;j<dim;j++) v[j]-=c[j];
            }
        }
    }
    std::vector<uint8_t> encode(std::vector<float> x) const {
        require(!x.empty() && x.size()%group==0,"bad vector shape");
        rotate(x,false);
        std::vector<uint8_t> p(x.size()/group*bytes());
        for(size_t i=0;i<x.size();i+=group) {
            auto a=p.data()+i/group*bytes();
            float d=put16(a,rms(x.data()+i,group));
            for(int j=0;j<group;j+=dim) {
                V v={};
                for(int k=0;k<dim;k++) v[k]=d==0 ? 0:x[i+j+k]/d;
                for(int s=0;s<stages;s++) {
                    int q=nearest(v,s);
                    put(a+2,bits,j/dim*stages+s,q);
                    for(int k=0;k<dim;k++) v[k]-=dict[s][q][k];
                }
            }
        }
        return p;
    }
    std::vector<float> decode(const std::vector<uint8_t> &p) const {
        require(!p.empty() && p.size()%bytes()==0,"bad packed VQ size");
        std::vector<float> x(p.size()/bytes()*group);
        for(size_t i=0;i<x.size();i+=group) {
            auto a=p.data()+i/group*bytes();
            float d=get16(a);
            for(int j=0;j<group;j+=dim) for(int s=0;s<stages;s++) {
                auto &v=dict[s][get(a+2,bits,j/dim*stages+s)];
                for(int k=0;k<dim;k++) x[i+j+k]+=d*v[k];
            }
        }
        rotate(x,true);
        return x;
    }
};
}
