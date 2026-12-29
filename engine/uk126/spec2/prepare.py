"""Build a second replay harness without editing the frozen initial probe or engine."""
from pathlib import Path
import sys
home=Path(__file__).resolve().parent
s=(home.parent/"spec"/"run.cpp").read_text()
def edit(old,new):
    global s
    if s.count(old)!=1:
        raise RuntimeError("original source diverged: "+old)
    s=s.replace(old,new)

# Include both ngram helpers under unique names, avoiding a dynamic symbol override.
src=(Path(sys.argv[1])/"common"/"ngram-map.cpp").read_text()
f=src[src.index("llama_tokens common_ngram_simple_draft("):src.index("// n-gram map\n")]
guard="if (copy_max < n_draft_min) {"
if f.count(guard)!=1:
    raise RuntimeError("need unchanged engine/common/ngram-map.cpp with N>M guard")
raw=f.replace("common_ngram_simple_draft(","probe_simple_stock(")
fixed=f.replace("common_ngram_simple_draft(","probe_simple_fixed(").replace(guard,"if (copy_max < std::min(n_draft_min,n_draft_max)) {")
edit('using namespace std;', '#include "ngram-map.h"\n#include "log.h"\n'+raw+fixed+'using namespace std;')
edit('none,mtp,sam,hybrid [tokens=32]', 'none,mtp,sam,hybrid,adaptive,long48,mtp1,conf1,conf3,ngram,ngfix,ng33,workspace [tokens=32]')
edit('row=="hybrid","bad mode"', '''row=="hybrid"||row=="ngram"||row=="ngfix"||row=="ng33"||
                row=="long48"||row=="mtp1"||row=="conf1"||row=="conf3"||row=="workspace","bad mode"''')
edit('row=="hybrid";modes.push_back(row);','''row=="hybrid"||row=="long48"||row=="mtp1"||row=="conf1"||row=="conf3";modes.push_back(row);''')
edit('bool mtp=mode=="mtp" || mode=="hybrid" || mode=="adaptive",sam=mode=="sam"||mode=="hybrid";','''bool long48=mode=="long48", width1=long48||mode=="mtp1"||mode=="conf1";
        bool ng=mode=="ngram"||mode=="ngfix"||mode=="ng33";
        bool mtp=mode=="mtp"||mode=="hybrid"||mode=="adaptive"||width1||mode=="conf3";
        bool sam=mode=="sam"||mode=="hybrid"||long48||mode=="workspace";''')
edit('sp.draft.n_max=mmax;', '''sp.draft.n_max=width1?1:mmax;
        sp.draft.p_min=(long48||mode=="conf1"||mode=="conf3")?0.75f:0.0f;''')
edit('sp.kettle_sam.n_max=sam&&mtp?min(mmax,smax):smax;', '''sp.kettle_sam.n_max=mode=="hybrid"?min(mmax,smax):smax;
        if(long48)sp.kettle_sam.min_match=48;
        if(mode=="workspace"){
            sp.kettle_sam.workspace=env("SPEC_WORKSPACE","");
            require(!sp.kettle_sam.workspace.empty(),"supply SPEC_WORKSPACE pointing to the synthetic fixture");
        }''')
edit('sp.kettle_sam.snap_mod4=mode=="sam";','sp.kettle_sam.snap_mod4=mode=="sam"||mode=="workspace";')
edit('cp.n_rs_seq=sp.need_n_rs_seq();','''// ngram-simple and a SAM wider than MTP both require extra recurrent rollback slots.
        cp.n_rs_seq=max(sp.need_n_rs_seq(),uint32_t(ng?3:(sam?sp.kettle_sam.n_max:0)));
        const uint32_t rollback=cp.n_rs_seq;''')
edit('if(mtp||sam) require(llama_n_rs_seq(t)>=sp.need_n_rs_seq()', 'if(mtp||sam||ng) require(llama_n_rs_seq(t)>=rollback')
edit('double draft_s=0,verify_s=0;', '''double draft_s=0,verify_s=0;
            vector<int> rival,blocks,first_draft;
            vector<float> margin;''')
edit('if(spec&&budget>0){','''if(ng && budget>0){
                    common_ngram_simple_config cfg={uint16_t(mode=="ng33"?3:4),3};
                    draft=(mode=="ngfix"?probe_simple_fixed:probe_simple_stock)(cfg,prompt,last);
                    if(int(draft.size())>budget)draft.resize(budget);
                }
                if(spec&&budget>0){''')
edit('size_t a=0;', '''size_t a=0;
                blocks.push_back(draft.size()+1);
                first_draft.push_back(draft.empty()?-1:draft.front());''')
edit('tokens.push_back(tok);', '''int runner=tok?0:1;
                    for(int i=0;i<V;i++) if(i!=tok&&p[i]>p[runner]) runner=i;
                    rival.push_back(runner);
                    margin.push_back(isfinite(p[runner])?p[tok]-p[runner]:-1);
                    tokens.push_back(tok);''')
edit('<<mmax\n', '<<sp.draft.n_max\n')
edit('out<<"]}"<<endl;',r'''auto extra=[&](const char *key,const auto&values){
                    out<<"],\\""<<key<<"\\":[";
                    for(size_t j=0;j<values.size();j++) out<<(j?",":"")<<values[j];
                };
                extra("rival",rival);extra("margin",margin);extra("blocks",blocks);extra("first_draft",first_draft);
                out<<"],\\"rollback\\":"<<rollback<<",\\"mtp_p_min\\":"<<sp.draft.p_min
                   <<",\\"sam_min_match\\":"<<sp.kettle_sam.min_match<<"}"<<endl;'''.replace(chr(92)*2,chr(92)))
(home/"run2.cpp").write_text(s)
