// UK-207. Native routed and shared matrix products. No fused layer or service claim.
#define main oracle_main
#include "../../quant/kernels/v1/test_kq3s_panel.cpp"
#undef main
#include <atomic>
#include <array>
#include <iostream>
#include <fstream>
#include <pthread.h>
#include <thread>
#include <barrier>
#include <stdexcept>
#include <numeric>
using namespace std;
extern "C" {
void ggml_gemv_kq3s_64_4x4_q8_1(int,float*,size_t,const void*,const void*,int,int);
void ggml_gemm_kq3s_64_4x4_q8_1(int,float*,size_t,const void*,const void*,int,int);
void kettle_repack_q8_1_to_4x4(const block_q8_1*const*,void*,int64_t);
void ggml_vec_dot_q8_0_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);
}
constexpr int B=16,J=9,nt=6,sz=1048576/64;
struct W{
 vector<block_kq3s_64x4> r;
 vector<unsigned char> q;
 void load(ifstream&in,ifstream&shape,bool shared,int K){
  size_t off,len;shape>>off>>len;if(!shape)abort();if(K==0)return;in.seekg(off);
  if(shared){
   if(len!=1114112)abort();q.resize(len);in.read((char*)q.data(),len);
  }else{
   if(len!=425984*256)abort();
   r.resize(sz*256/4);vector<block_kq3s_64> tmp(sz);
   for(int i=0;i<256;i++){
    in.read((char*)tmp.data(),425984);
    repack_kq3s_64_to_r4k4(tmp.data(),r.data()+i*sz/4,1048576/K,K/64);
   }
  }
  if(!in)abort();
 }
 void mul(int e,int K,const block_q8_1*x,float*y){
  int n=1048576/K;
  if(e<256)ggml_gemv_kq3s_64_4x4_q8_1(K,y,n,r.data()+sz/4*e,x,1,n);
  else{
   unsigned char tmp[34*64];
   for(int j=0;j<K/32;j++){memcpy(tmp+34*j,x+j,2);memcpy(tmp+34*j+2,x[j].qs,32);}
   for(int j=0;j<n;j++)ggml_vec_dot_q8_0_q8_0(K,y+j,0,q.data()+j*34*(K/32),0,tmp,0,1);
  }
 }
} w[2][3];
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <limits>
#include <string>
using Tick=chrono::steady_clock;
constexpr int lanes=8,N=B*J;
static int cpus[nt]={0,2,4,16,17,18};
struct Task {
 int cls=0,expert=0;
 array<int,4> positions{};
 int batch()const{return cls&1?4:1;}
 int width()const{return cls&2?512:2048;}
 bool shared()const{return cls>=4;}
};
struct alignas(64) Output{float y[2048];};
using Results=array<Output,N*2>;
static Results measured,reference_y,grouped_y;
static block_q8_1 activations[2][B][64];
struct alignas(64) Sample {double us; int cpu;int count;int positions;};
static array<Sample,nt> worker_time;
static void pin(int cpu){
#ifdef __linux__
 cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpu,&set);
 if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set)||sched_getcpu()!=cpu)abort();
#else
 (void)cpu;abort(); // Linux topology only
#endif
}
static int current_cpu(){
#ifdef __linux__
 return sched_getcpu();
#else
 return -1;
#endif
}
static void fill_inputs(unsigned seed){
 mt19937 g(seed);normal_distribution<float> gaussian(0,.13f);
 for(int k=0;k<2;k++)for(int b=0;b<B;b++){
   float x[2048];for(auto &v:x)v=gaussian(g);
   quantize_row_q8_1_ref(x,activations[k][b],k?512:2048);
 }
}
static void multiply(const Task &t,Results &res,bool independent=false){
 const int k=t.width(),m=1048576/k,down=k==512;
 const int offset=N*down;
 auto &a=w[t.shared()][down?2:0];
 const block_q8_1 *xs[4];
 for(int i=0;i<t.batch();i++)xs[i]=activations[down][t.positions[i]/J];
 if(t.shared()||t.batch()==1||independent){
   for(int i=0;i<t.batch();i++)a.mul(t.expert,k,xs[i],res[offset+t.positions[i]].y);
   return;
 }
 alignas(64) block_q8_1x4 qa[64];
 alignas(64) float slab[4*2048];
 kettle_repack_q8_1_to_4x4(xs,qa,k);
 ggml_gemm_kq3s_64_4x4_q8_1(k,slab,m,a.r.data()+sz/4*t.expert,qa,4,m);
 for(int i=0;i<4;i++)memcpy(res[offset+t.positions[i]].y,slab+i*m,m*sizeof(float));
}
static double middle(vector<double> x){
 if(x.empty())abort();
 sort(x.begin(),x.end());return (x[x.size()/2]+x[(x.size()-1)/2])/2;
}
static vector<Task> make_tasks(ifstream& shape){
 array<vector<int>,257> jobs;
 for(int t=0;t<B;t++){
   for(int k=0;k<8;k++){int e;shape>>e;if(!shape||e<0||e>255)abort();jobs[e].push_back(t*J+k);}
   jobs[256].push_back(t*J+8);
 }
 vector<Task> tasks;
 for(int down=0;down<2;down++)for(int e=0;e<=256;e++){
   auto &ids=jobs[e];
   for(size_t p=0;p<ids.size();){
     // Keep four shared tokens as singletons and twelve as three four-token groups.
     const bool group=ids.size()-p>=4&&(e!=256||p<12);
     Task task;task.cls=(e==256?4:0)+2*down+int(group);task.expert=e;
     for(int j=0;j<task.batch();j++)task.positions[j]=ids[p++];
     tasks.push_back(task);
   }
 }
 return tasks;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 ifstream in(argv[1],ios::binary|ios::ate),shape(argv[2]);size_t len;shape>>len;
 if(!shape||size_t(in.tellg())!=len)return 3;
 for(int i=0;i<2;i++)for(int a=0;a<3;a++)w[i][a].load(in,shape,i,a==0?2048:a==2?512:0);
 in.close();
 auto fit=make_tasks(shape);
 vector<vector<Task>> hold;
 for(int i=0;i<3;i++)hold.push_back(make_tasks(shape));
 int extra;if(shape>>extra)abort();
 array<vector<Task>,lanes> catalog;
 for(auto &t:fit)catalog[t.cls].push_back(t);
 for(auto &v:catalog)if(v.empty())abort();
 ofstream profile(argv[3]);
 if(!profile)return 4;
 profile<<"class,kind,K,batch,impl,rep,cpu,core,us_per_task\n";
 cout<<"window,rep,mode,tasks,positions,P_positions,E_positions,us,dispatch_us,max_worker_us,min_worker_us,max_abs_single,rel_l2_single,exact_grouped,placement_ok\n";
 cout<<setprecision(10);profile<<setprecision(10);
 array<vector<Task>,nt> queues;
 array<Results*,nt> calout{};
 for(auto &p:calout)p=new Results{};
 bool quit=false,training=false;
 barrier fence(nt+1);vector<thread>pool;
 for(int i=0;i<nt;i++)pool.emplace_back([&,i](){
  pin(cpus[i]);
  for(;;){
   fence.arrive_and_wait();if(quit)return;
   auto &dst=training?*calout[i]:measured;
   auto t=Tick::now();int p=0;
   for(auto &job:queues[i]){multiply(job,dst);p+=job.batch();}
   double us=chrono::duration<double,micro>(Tick::now()-t).count();
   worker_time[i]={us,current_cpu(),int(queues[i].size()),p};
   fence.arrive_and_wait();
  }
 });
 auto kick=[&](){
   auto start=Tick::now();fence.arrive_and_wait();fence.arrive_and_wait();
   auto t=chrono::duration<double,micro>(Tick::now()-start).count();
   for(int j=0;j<nt;j++)if(worker_time[j].cpu!=cpus[j]||worker_time[j].count!=int(queues[j].size()))abort();
   return t;
 };
 mt19937 gen(116087);
 array<array<vector<double>,lanes>,2> samples;
 array<array<double,lanes>,2> cost{};
 training=true;fill_inputs(7117);
 vector<int> classes(lanes);iota(classes.begin(),classes.end(),0);
 for(int rep=-2;rep<9;rep++){
  shuffle(classes.begin(),classes.end(),gen);
  for(int cls:classes){
   auto &cat=catalog[cls];
   const int take=cls&1?4:12;
   for(int i=0;i<nt;i++){
    queues[i].clear();
    for(int j=0;j<take;j++)queues[i].push_back(cat[(i*3+j+rep+2)%cat.size()]);
   }
   kick();
   if(rep<0)continue;
   for(int i=0;i<nt;i++){
    auto &t=cat.front();const double us=worker_time[i].us/take;
    if(!isfinite(us)||us<=0)abort();
    samples[i>=3][cls].push_back(us);
    profile<<cls<<','<<(t.shared()?"q8_0":"kq3s64")<<','<<t.width()<<','<<t.batch()<<','<<(t.shared()?"dot":t.batch()==4?"gemm":"gemv")<<','<<rep<<','<<worker_time[i].cpu<<','<<(i<3?"P":"E")<<','<<us<<'\n';
   }
  }
 }
 for(int c=0;c<lanes;c++)for(int kind=0;kind<2;kind++)cost[kind][c]=middle(samples[kind][c]);
 profile.flush();if(!profile.good())abort();
 training=false;
 for(int win=0;win<3;win++){
   auto &tasks=hold[win];fill_inputs(8119+win);
   memset(&reference_y,255,sizeof(reference_y));memset(&grouped_y,255,sizeof(grouped_y));
   for(auto &t:tasks){multiply(t,reference_y,true);multiply(t,grouped_y);}
   double err=0,z=0,delta=0;
   for(int i=0;i<N*2;i++)for(int k=0;k<(i<N?512:2048);k++){
    const double a=reference_y[i].y[k],b=grouped_y[i].y[k];
    if(!isfinite(a)||!isfinite(b))abort();
    z+=a*a;delta+=(a-b)*(a-b);err=max(err,abs(a-b));
   }
   double rel=sqrt(delta/z);if(!isfinite(rel)||rel>1e-5){cerr<<"single/group mismatch "<<err<<' '<<rel<<endl;abort();}
   vector<int> modes={0,1,2,3};
   for(int rep=-2;rep<12;rep++){
    shuffle(modes.begin(),modes.end(),gen);
    for(int mode:modes){
     memset(&measured,255,sizeof(measured));
     auto start=Tick::now();
     for(auto &q:queues)q.clear();
     array<double,nt> predicted{};
     array<unsigned char,N*2> coverage{};
     // Same order and list scheduler across arms. Only the cost weights change.
     for(auto &t:tasks){
      int which=0;double finish=numeric_limits<double>::infinity();
      for(int i=0;i<nt;i++){
       const int kind=i>=3;
       double duration=t.batch();
       if(mode==1&&kind)duration*=1.98;
       else if(mode==2&&kind)duration*=cost[1][t.cls]/cost[0][t.cls];
       else if(mode==3)duration=cost[kind][t.cls];
       const auto candidate=predicted[i]+duration;
       if(candidate<finish){finish=candidate;which=i;}
      }
      for(int j=0;j<t.batch();j++)if(++coverage[(t.width()==512?N:0)+t.positions[j]]!=1)abort();
      queues[which].push_back(t);predicted[which]=finish;
     }
     if(!all_of(coverage.begin(),coverage.end(),[](auto n){return n==1;}))abort();
     const double dispatch=kick(),elapsed=chrono::duration<double,micro>(Tick::now()-start).count();
     double first=1e12,last=0;int p=0,e=0;
     for(int i=0;i<nt;i++){
      first=min(first,worker_time[i].us);last=max(last,worker_time[i].us);
      (i<3?p:e)+=worker_time[i].positions;
     }
     if(p+e!=2*N||memcmp(&measured,&grouped_y,sizeof(measured)))abort();
     if(rep>=0)cout<<(win+1)<<','<<rep<<','<<mode<<','<<tasks.size()<<','<<(p+e)<<','<<p<<','<<e<<','<<elapsed<<','<<dispatch<<','<<last<<','<<first<<','<<err<<','<<rel<<",1,1"<<endl;
    }
   }
 }
 quit=true;fence.arrive_and_wait();for(auto &t:pool)t.join();
 for(auto *p:calout)delete p;
}
