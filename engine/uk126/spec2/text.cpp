// Convert spec_probe JSONL token arrays using the exact GGUF vocabulary.
// No inference context is allocated. Each invocation loads only the vocabulary.
#include "llama.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using json=nlohmann::json;
int main(int argc,char **argv) try {
    if(argc<3) throw std::runtime_error("usage: spec_text MODEL.gguf PROFILE.jsonl [PROFILE.jsonl ...]");
    llama_backend_init();
    auto p=llama_model_default_params();
    p.n_gpu_layers=0;p.vocab_only=true;p.load_mtp=false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],p),llama_model_free);
    if(!m)throw std::runtime_error("vocab load failed");
    const auto *v=llama_model_get_vocab(m.get());
    for(int i=2;i<argc;i++) {
        std::ifstream in(argv[i]);if(!in)throw std::runtime_error(std::string("missing ")+argv[i]);
        std::string line;
        while(std::getline(in,line)) {
            auto r=json::parse(line);
            const auto tokens=r.at("tokens").get<std::vector<llama_token>>();
            if(tokens.empty()||tokens.size()>65536)throw std::runtime_error("bad token count");
            for(auto t:tokens) if(t<0||t>=llama_vocab_n_tokens(v))throw std::runtime_error("bad token ID");
            std::vector<char> buf(tokens.size()*16+128);
            int n=llama_detokenize(v,tokens.data(),tokens.size(),buf.data(),buf.size(),false,true);
            if(n<0&&n>=-16777216) {
                buf.resize(-n);
                n=llama_detokenize(v,tokens.data(),tokens.size(),buf.data(),buf.size(),false,true);
            }
            if(n<0) throw std::runtime_error("detokenization failed");
            json out={{"profile",argv[i]},{"mode",r.at("mode")},{"case",r.at("case")},
                      {"text",std::string(buf.data(),size_t(n))}};
            std::cout<<out.dump(-1,' ',false,json::error_handler_t::replace)<<'\n';
        }
    }
    m.reset();llama_backend_free();
    return 0;
} catch(const std::exception &e){
    std::cerr<<"spec_text: "<<e.what()<<"\n";return 1;
}
