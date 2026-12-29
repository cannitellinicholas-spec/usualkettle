// UK207. Full layer-3 expert paths including activation, reduction and router.
// Inputs are earlier tokens' embedding vectors, not layer-3 hidden-state captures.
#include "shared.inc"
extern "C" void dequantize_row_q6_K(const void*,float*,int64_t);
constexpr int windows=11,D=2048,H=512;
struct Window {float x[B][D];int expert[B][8];};
static Window data_windows[windows];
static float norm[D],router[256][D],shared_gate[D],weight[B][J],normalized[B][D];
static double price[2][8];
static float result[N][D];
using LayerOut=array<array<float,D>,B>;
static LayerOut serial,single,measured_out;
static vector<Task> pending;
static float dot(const float *x,const float *y){
 auto a=_mm256_setzero_ps(),b=a,c=a,d=a;
 for(int i=0;i<D;i+=32){
   a=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(y+i),a);
   b=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+8),_mm256_loadu_ps(y+i+8),b);
   c=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+16),_mm256_loadu_ps(y+i+16),c);
   d=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+24),_mm256_loadu_ps(y+i+24),d);
 }
 auto s=_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d));
 auto z=_mm_add_ps(_mm256_extractf128_ps(s,1),_mm256_castps256_ps128(s));
 z=_mm_add_ps(z,_mm_movehl_ps(z,z));
 return _mm_cvtss_f32(_mm_add_ss(z,_mm_shuffle_ps(z,z,1)));
}
static void route(const Window&u,bool choose){
 int jobs[257][B],count[257]={};
 for(int t=0;t<B;t++){
  auto *x=normalized[t];float scale=1.f/sqrtf(dot(u.x[t],u.x[t])/D+1e-6f);
  for(int i=0;i<D;i++)x[i]=u.x[t][i]*scale*norm[i];
  quantize_row_q8_1_ref(x,activations[0][t],D);
  float logits[256];int ids[256];
  for(int e=0;e<256;e++){ids[e]=e;logits[e]=dot(x,router[e]);}
  if(choose)partial_sort(ids,ids+8,ids+256,[&](int a,int b){return logits[a]>logits[b];});
  else memcpy(ids,u.expert[t],8*sizeof(int));
  float maximum=-numeric_limits<float>::infinity();
  for(int i=0;i<8;i++)maximum=max(maximum,logits[ids[i]]);
  float z=0;
  for(int i=0;i<8;i++){
   int e=ids[i];if(count[e]>=B)abort();
   jobs[e][count[e]++]=t*J+i;
   z+=weight[t][i]=expf(logits[e]-maximum);
  }
  for(int i=0;i<8;i++)weight[t][i]/=z;
  weight[t][8]=1.f/(1.f+expf(-dot(x,shared_gate)));jobs[256][count[256]++]=t*J+8;
 }
 pending.clear();
 for(int e=0;e<=256;e++)for(int j=0;j<count[e];){
   Task a;a.expert=e;a.cls=(e==256?4:0)+(count[e]-j>=4);
   for(int b=0;b<a.batch();b++)a.positions[b]=jobs[e][j++];
   pending.push_back(a);
 }
}
static void ffn(const Task&t,bool disable_group=false){
 int n=t.batch();bool grouped=n==4&&!t.shared()&&!disable_group;
 alignas(64) float gate[4*H],up[4*H],down[4*D];
 alignas(64) block_q8_1 middle_q[4][16];alignas(64) block_q8_1x4 q[64];
 auto weights=w[t.shared()];const block_q8_1*xs[4];
 for(int k=0;k<n;k++)xs[k]=activations[0][t.positions[k]/J];
 if(grouped)kettle_repack_q8_1_to_4x4(xs,q,D);
 auto apply=[&](int idx,int K,float*y){
    int m=1048576/K;
    if(grouped)ggml_gemm_kq3s_64_4x4_q8_1(K,y,m,weights[idx].r.data()+sz/4*t.expert,q,4,m);
    else for(int k=0;k<n;k++)weights[idx].mul(t.expert,K,xs[k],y+k*m);
 };
 apply(0,D,gate);apply(1,D,up);
 for(int j=0;j<n*H;j++)gate[j]=up[j]*gate[j]/(1.f+expf(-gate[j]));
 for(int k=0;k<n;k++){
  quantize_row_q8_1_ref(gate+k*H,middle_q[k],H);xs[k]=middle_q[k];
 }
 if(grouped)kettle_repack_q8_1_to_4x4(xs,q,H);
 apply(2,H,down);
 for(int k=0;k<n;k++)memcpy(result[t.positions[k]],down+k*D,D*sizeof(float));
}
static void reduce_outputs(LayerOut&dst){
 for(int t=0;t<B;t++){
    auto *p=dst[t].data();fill_n(p,D,0.f);
    for(int j=0;j<J;j++)for(int i=0;i<D;i++)p[i]+=result[t*J+j][i]*weight[t][j];
 }
}
static void setup(ifstream&in,ifstream&shape){
 size_t len;shape>>len;if(!shape||size_t(in.tellg())!=len)abort();
 for(int i=0;i<2;i++)for(int j=0;j<3;j++)w[i][j].load(in,shape,i,j==2?H:D);
 auto read=[&](void*dst,size_t n){
   size_t off,bytes;shape>>off>>bytes;if(!shape||bytes!=n)abort();
   in.seekg(off);if(!in.read((char*)dst,n))abort();
 };
 read(norm,sizeof(norm));read(router,sizeof(router));read(shared_gate,sizeof(shared_gate));
 size_t off,bytes;shape>>off>>bytes;
 for(auto&p:price)for(double&v:p){shape>>v;if(!shape||!isfinite(v)||v<=0)abort();}
 for(auto&u:data_windows)for(int t=0;t<B;t++){
   alignas(64) char raw[1680];size_t id;shape>>id;
   if(!shape||id>=bytes/1680)abort();
   in.seekg(off+id*1680);if(!in.read(raw,sizeof(raw)))abort();
   dequantize_row_q6_K(raw,u.x[t],D);
   for(int &e:u.expert[t]){shape>>e;if(!shape||e<0||e>255)abort();}
 }
}
int main(int argc,char**argv){
 if(argc!=3)return 1;
 ifstream in(argv[1],ios::binary|ios::ate),shape(argv[2]);setup(in,shape);in.close();
 cout<<"window,route,rep,mode,tasks,positions,p_count,e_count,total_us,router_us,schedule_us,experts_us,reduce_us,max_abs_vs_single,rel_l2_vs_single,placement_ok,serial_exact"<<endl<<setprecision(10);
 vector<thread>pool;barrier syncgate(nt+1);
 bool done=false;int mode=0,arm=0;array<vector<int>,nt>queues;atomic<int>cursor;
 array<int,nt>positions,placement;
 for(int i=0;i<nt;i++)pool.emplace_back([&,i](){

  while(true){
    syncgate.arrive_and_wait();if(done)return;
    // Every worker reasserts its selected affinity outside the scored interval.
    pin(arm>=5?2*i:cpus[i]);
    syncgate.arrive_and_wait();
    syncgate.arrive_and_wait();
    int n=0;
    auto go=[&](int k){ffn(pending[k]);n+=pending[k].batch();};
    if(mode==4){for(;;){int k=cursor.fetch_add(1,memory_order_relaxed);if(k>=int(pending.size()))break;go(k);}}
    else for(int k:queues[i])go(k);
    positions[i]=n;placement[i]=current_cpu();
    syncgate.arrive_and_wait();
  }
 });
 auto us=[](auto a,auto b){return chrono::duration<double,micro>(b-a).count();};
 mt19937 gen(22807);
 for(int win=0;win<windows;win++)for(int opt=0;opt<2;opt++){
  auto &u=data_windows[win];
  route(u,opt);
  for(auto&t:pending)ffn(t,true);
  reduce_outputs(single);
  for(auto&t:pending)ffn(t);
  reduce_outputs(serial);
  double z=0,delta=0,maxerr=0;
  for(int t=0;t<B;t++)for(int i=0;i<D;i++){
   double a=single[t][i],b=serial[t][i];if(!isfinite(a)||!isfinite(b))abort();
   z+=a*a;delta+=(a-b)*(a-b);maxerr=max(maxerr,abs(a-b));
  }
  double rel=sqrt(delta/z);if(!(rel<=1e-5)){cerr<<"L2 mismatch "<<rel<<endl;abort();}
  vector<int>modes={0,1,2,3,4,5,6};
  for(int rep=-2;rep<6;rep++){
   shuffle(modes.begin(),modes.end(),gen);
   for(int m:modes){
    arm=m;mode=m==5?0:m==6?4:m;
    syncgate.arrive_and_wait();syncgate.arrive_and_wait();
    memset(result,255,sizeof(result));
    auto a=Tick::now();route(u,opt);auto b=Tick::now();
    if(mode==4)cursor=0;
    else{
      for(auto &q:queues)q.clear();
      double predicted[nt]={};
      for(int j=0;j<int(pending.size());j++){
        const auto &job=pending[j];const int cls=job.cls;
        int best=0;double end=numeric_limits<double>::infinity();
        for(int i=0;i<nt;i++){
          int c=i>=3;
          double dur=job.batch();
          if(mode==1&&c)dur*=1.98;
          if(mode==2&&c)dur*=(2*price[1][cls]/price[0][cls]+price[1][cls+2]/price[0][cls+2])/3;
          if(mode==3)dur=2*price[c][cls]+price[c][cls+2];
          if(predicted[i]+dur<end){end=predicted[i]+dur;best=i;}
        }
        queues[best].push_back(j);predicted[best]=end;
      }
    }
    auto c=Tick::now();syncgate.arrive_and_wait();syncgate.arrive_and_wait();auto d=Tick::now();
    reduce_outputs(measured_out);auto end=Tick::now();
    int p=0,e=0;
    for(int i=0;i<nt;i++){if(placement[i]!=(arm>=5?2*i:cpus[i]))abort();((arm>=5||i<3)?p:e)+=positions[i];}
    if(p+e!=N||memcmp(&measured_out,&serial,sizeof(serial)))abort();
    if(rep>=0)cout<<win+1<<','<<opt<<','<<rep<<','<<arm<<','<<pending.size()<<','<<N<<','<<p<<','<<e<<','<<us(a,end)<<','<<us(a,b)<<','<<us(b,c)<<','<<us(c,d)<<','<<us(d,end)<<','<<maxerr<<','<<rel<<",1,1"<<endl;
   }
  }
 }
 done=true;syncgate.arrive_and_wait();for(auto&t:pool)t.join();
}
