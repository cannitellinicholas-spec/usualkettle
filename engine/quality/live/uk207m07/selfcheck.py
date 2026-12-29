"""Check extracted M07 scheduling source with serialized ticket claims, no GGML or model calls."""
import sys,hashlib,os,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]).read_text()
assert hashlib.sha256(src.encode()).hexdigest()==(root/'AFTER.sha256').read_text().split()[0]
def cut(first,stop):
    a=src.index(first)
    return src[a:src.index(stop,a)]
code=r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <random>
using namespace std;
struct Pool{ int current; } pool;
struct Args{ Pool *threadpool=&pool; } params0;
static int ggml_threadpool_chunk_add(Pool *p,int n){return (p->current+=n)-n;}
static void ggml_threadpool_chunk_set(Pool *p,int n){p->current=n;}
static bool enable;
namespace uk207{ static bool enabled(){return enable;} }
#define KETTLE_UK126_PILOT 1
int main(){
 constexpr bool is_kq3s_64=true,NEEDS_WHT64=false;constexpr int n_ids=8,n_as=256;
 Args *params=&params0;int total=0,queued=0,controls=0;
 mt19937 gen(739);
 for(int ne12:{1,2,3,4,5,9,16,128})for(int nth:{1,2,3,4,6,7,8})
 for(int BP:{0,1})for(int width:{512,2048})for(int enabled:{0,1})
 for(int hot_ids:{0,1})for(int buckets:{1,8,11,12,14,32,256}){
    enable=enabled;const int ne01=width,ne00=1048576/width;
    int64_t matrix_row_counts[256]={};int visits[256]={},next[256]={};int count=0;
    for(int token=0;token<ne12;token++)for(int id=0;id<n_ids;id++){
       int e=gen()%(buckets+1);if(e==buckets)continue; // -1 / masked
       matrix_row_counts[e]++;
    }
    for(auto n:matrix_row_counts)count+=n>0;
    const bool expected=enable&&!hot_ids&&ne12>=4&&nth>1&&count>=2*nth;
    for(int ith=0;ith<nth;ith++){
''' +cut('        bool queue_candidate = false;', '            // initialize matrix_row_counts')+r'''
        }
''' +cut('        // Local lists keep the existing workspace size','            const auto * src0_cur = (const char *) src0->data + cur_a*nb02;')+r'''
            assert(whole==expected);
            const int lanes=BP?8:4;
''' +cut('            int64_t src0_cur_start = whole ?', '#ifdef KETTLE_UK126_PILOT')+r'''
            assert(src0_cur_start==next[cur_a]);
            assert(src0_cur_end<=ne01&&src0_cur_end%lanes==0);
            next[cur_a]=src0_cur_end;
            visits[cur_a]++;
        }
        assert(whole==expected);
    }
    for(int e=0;e<256;e++){
       assert(next[e]==(matrix_row_counts[e]?ne01:0));
       assert(visits[e]==(matrix_row_counts[e]?(expected?1:nth):0));
    }
    total++;queued+=expected;controls+=!expected;
 }
 printf("%d serialized assignment cases, %d queue and %d fallback. No duplicate or missing expert row ranges.\n",total,queued,controls);
}
'''
with tempfile.TemporaryDirectory(dir=root) as work:
    env=dict(os.environ,TMPDIR=work,CLANG_MODULE_CACHE_PATH=work)
    exe=Path(work)/'test'
    subprocess.run(['nice','-n','12','c++','-x','c++','-','-O2','-std=c++17','-o',str(exe)],cwd=work,input=code,text=True,env=env,check=True)
    subprocess.run(['nice','-n','12',str(exe)],cwd=work,env=env,check=True)
