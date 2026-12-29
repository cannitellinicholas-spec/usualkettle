#pragma once
// UK-158. Compute exact Q6_K dot products for the blocks surviving
// Cauchy-Schwarz screening. Keep a complete native scan for every comparison.
struct Center {
    array<float,dim> mu{};
    array<int,64> ids{};
    float radius=0;
};
static double dot(const float*a,const float*b) {
    double total=0;
    for(int i=0;i<dim;i++)total+=double(a[i])*b[i];
    return total;
}
static void centroid(const char *path,int limit) {
    ggml_cpu_init();
    draft::Projection head;head.prepare(path,vocab,false);
    auto *w=head.matrix;
    const auto *tt=ggml_get_type_traits(GGML_TYPE_Q6_K);
    const auto *ct=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
    check(tt->to_float&&ct->vec_dot&&ct->vec_dot_type==GGML_TYPE_Q8_K,"expected Q6_K × Q8_K");
    auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const size_t block=ggml_type_size(GGML_TYPE_Q8_K);
    check(q8&&block==292&&ggml_blck_size(GGML_TYPE_Q8_K)==256,"expected M06 Q8_K layout");
    auto weight=[&](int id){return static_cast<const char*>(w->data)+w->nb[1]*id;};
    vector<Center> contiguous(vocab/64),cosine(vocab/64);
    constexpr int tile=512; // balanced cosine splits within each tile
    vector<float> deq(tile*dim);
    auto row=[&](int i){return deq.data()+i*dim;};
    vector<double> inv(tile),scores(tile);
    auto start=Clock::now();
    double mean_norm=0;
    for(int base=0;base<vocab;base+=tile) {
        const int count=min(tile,vocab-base);
        for(int i=0;i<count;i++) {
            tt->to_float(weight(base+i),row(i),dim);
            double n=sqrt(dot(row(i),row(i)));mean_norm+=n;inv[i]=n>0?1/n:0;
        }
        vector<int> ids(count);iota(ids.begin(),ids.end(),0);
        auto populate=[&](vector<Center>&groups) {
            for(int i=0;i<count;i+=64){
                auto &c=groups[(base+i)/64];
                for(int j=0;j<64;j++) {
                    int id=ids[i+j];c.ids[j]=base+id;
                    for(int k=0;k<dim;k++)c.mu[k]+=row(id)[k]*(1.f/64);
                }
                for(int j=0;j<64;j++) {
                    double dist=0;const float *v=row(ids[i+j]);
                    for(int k=0;k<dim;k++){double d=double(v[k])-c.mu[k];dist+=d*d;}
                    c.radius=max(c.radius,float(sqrt(dist)));
                }
            }
        };
        populate(contiguous);
        // Last partial tile may contain a non-power of two number of groups.
        auto split=[&](auto &self,int lo,int hi)->void {
            if(hi-lo<=64) return;
            const int mid=lo+((hi-lo)/128)*64;
            int a=ids[lo],b=ids[hi-1];
            array<float,dim> diff{};
            for(int k=0;k<dim;k++)diff[k]=float(row(a)[k]*inv[a]-row(b)[k]*inv[b]);
            for(int i=lo;i<hi;i++) scores[ids[i]]=dot(row(ids[i]),diff.data())*inv[ids[i]];
            nth_element(ids.begin()+lo,ids.begin()+mid,ids.begin()+hi,[&](int i, int j){
                return scores[i]>scores[j]||(scores[i]==scores[j]&&i<j);
            });
            self(self,lo,mid);self(self,mid,hi);
        };
        split(split,0,count);
        populate(cosine);
    }
    mean_norm/=vocab;
    cerr<<"centroid geometry setup seconds="<<secs(start)<<" mean row norm="<<mean_norm<<endl;
    cout<<"row,layout,groups,mean_radius_over_mean_row_norm,exact_rows,groups_skipped,ref_top1,candidate_top1,ref_score,candidate_score,seconds\n";
    Input src;
    ifstream exact("exact.bin",ios::binary);
    vector<float> x(dim),ref(vocab);
    vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_K,dim));
    int idx=0;
    while(idx<limit&&src.next()) {
        exact.read(reinterpret_cast<char*>(ref.data()),vocab*sizeof(float));
        check(bool(exact),"missing exact reference");
        const int winner=max_element(ref.begin(),ref.end())-ref.begin();
        q8(src.x.data(),q.data(),dim);
        // The scalar bound must use the same quantized activation as vec_dot.
        for(int k=0;k<dim;k+=256) {
            auto *p=q.data()+(k/256)*block;
            float scale;memcpy(&scale,p,4);
            for(int j=0;j<256;j++)x[k+j]=scale*static_cast<int8_t>(p[4+j]);
        }
        const double norm=sqrt(dot(x.data(),x.data()));
        for(auto *g:{&contiguous,&cosine}) {
            auto t=Clock::now();vector<pair<double,int>> ranking;double rmean=0;
            for(int i=0;i<int(g->size());i++) {
                auto &c=(*g)[i];
                rmean+=c.radius;
                ranking.emplace_back(dot(c.mu.data(),x.data())+norm*c.radius,i);
            }
            sort(ranking.rbegin(),ranking.rend());
            int rows=0,best_id=-1;float best=-INFINITY;
            for(auto [upper,group]:ranking){
                if(upper+.001<best) break;
                for(int id:(*g)[group].ids){
                    float val;
                    ct->vec_dot(dim,&val,0,weight(id),0,q.data(),0,1);
                    if(val>best||(val==best&&id<best_id)){best=val;best_id=id;}
                    ++rows;
                }
            }
            double dt=secs(t);
            cout<<idx<<","<<(g==&contiguous?"contiguous":"cosine512")<<","<<g->size()<<","
                <<rmean/g->size()/mean_norm<<","<<rows<<","<<(vocab-rows)/64<<","
                <<winner<<","<<best_id<<","<<ref[winner]<<","<<best<<","<<dt<<"\n";
        }
        ++idx;
    }
    check(idx>0,"no rows for centroid");
}
