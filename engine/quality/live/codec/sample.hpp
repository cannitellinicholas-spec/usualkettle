// Offline tests exercise the previous matrix study's compiled native reference.
// Production builds use ggml_quantize_chunk in study.hpp instead.
inline Row native(const Row &x,ggml_type t,const Row &importance={}) {
    static auto handle=dlopen(std::getenv("UK_SAMPLE_NATIVE"),RTLD_NOW);
    require(handle!=nullptr,"sample library");
    using Fn=int(*)(int,int,const float*,float*,void*,const float*,int);
    static auto fn=reinterpret_cast<Fn>(dlsym(handle,"run"));
    require(fn!=nullptr,"sample reference");
    Row out(x.size());
    std::vector<uint8_t> bytes(x.size());
    for(size_t i=0;i<x.size();i+=K) {
        int n=fn(t,K,x.data()+i,out.data()+i,bytes.data(),importance.empty()?nullptr:importance.data(),1);
        require(n>0 && n<=K,"sample encode");
    }
    return out;
}
