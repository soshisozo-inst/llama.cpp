// SPDX-License-Identifier: MIT
// Independent single-thread replay of synthetic-prompt activations saved by 0.3.
#include "legacy.h"
#include "gqa.h"
#include <array>
#include <memory>
#include <set>

namespace {
constexpr int ROUNDS=12, PROFILE_ROUNDS=5;
enum Method { dense03, guard03, dense1, dense4, strict4, adaptive4, METHODS };
const char* const labels[]={"dense03","guard03","dense1","dense4","strict4","adaptive4"};
struct Phase {
    double qk=0, soft=0, select=0, values=0;
    OldPhase old{};
};
struct Diag {
    unsigned kept=0;
    double mass=1,delta_p=0,output_err=0,cosine=1;
    bool fallback=false,quality=false;
};
struct Work {
    std::vector<float> out, prob;
    std::vector<int> ids, all;
    std::array<int,32> kept{};
    std::array<bool,32> fallback{};
    explicit Work(const Data& x):out(x.hq*x.dv),prob(x.hq*x.n),ids(x.hq*x.n),all(x.n) {
        std::iota(all.begin(),all.end(),0);
    }
};
struct Stats {
    std::array<double,ROUNDS> elapsed{};
    std::array<Diag,32> diag{};
    Phase phase{};
};
static volatile double sink04=0;
static double checksum(const Work& w){
    double s=0; for(size_t j=0;j<w.out.size();j++)s+=w.out[j]*double(j%13+1);return s;
}
// Selection depends on computed scores only. Reuse them even for a full V sum.
// Compact ids in increasing order. Avoid sorting and a second QK pass.
static int choose(const float* prob,int n,float factor,int* ids,float& inv){
    const float cutoff=factor/float(n);
    int k=0; double omitted=0;
    for(int i=0;i<n;i++){
        bool take=prob[i]>=cutoff;
        ids[k]=i;k+=int(take);
        omitted+=take?0.0:double(prob[i]);
    }
    if(k==0||k*10>7*n||!(omitted<=0.015)){
        inv=1;return n;
    }
    // Normalize by actual selected mass; never use captured output/p for selection.
    double retained=0;for(int i=0;i<k;i++)retained+=prob[ids[i]];
    if(!(retained>0.0)){inv=1;return n;}
    inv=float(1.0/retained);
    return k;
}
static void selected_values(const Data& x,int h,const int* ids,int kept,float inv,
                            float* out,const float* prob){
    const int g=h/(x.hq/x.hk);
    const float* v=x.v.data()+size_t(g)*x.n*x.dv;
    std::fill_n(out,x.dv,0.f);
    for(int j=0;j<kept;j++){
        const int i=ids[j];
        axpy(out,v+size_t(i)*x.dv,prob[i]*inv,x.dv);
    }
}
template<bool Profile=false>
static void execute(const Data& x,const Index& idx,Method which,Work& w,Phase* ph=nullptr){
    if(which==dense03||which==guard03){
        for(int h=0;h<32;++h){
            auto r=which==dense03 ? attn(x,h,w.all) :
                filter<Profile>(x,idx,h,w.all,true,Profile ? &ph->old : nullptr);
            std::copy(r.out.begin(),r.out.end(),w.out.data()+h*x.dv);
            w.kept[h]=int(r.ids.size());w.fallback[h]=r.fallback;
            // No validation copies in timed runs (apart from the shared head output).
            if constexpr(Profile){
                std::copy(r.ids.begin(),r.ids.end(),w.ids.data()+h*x.n);
                if(which==dense03)std::copy(r.probs.begin(),r.probs.end(),w.prob.data()+h*x.n);
            }
        }
        return;
    }
    int group=which==dense1?1:4;
    for(int h=0;h<32;h+=group){
        float *out=w.out.data()+h*x.dv,*prob=w.prob.data()+h*x.n;
        Clock::time_point t{};
        if constexpr(Profile)t=Clock::now();
        grouped_scores(x,h,group,prob);
        if constexpr(Profile){ph->qk+=ms(t);t=Clock::now();}
        grouped_softmax(x,group,prob);
        if constexpr(Profile){ph->soft+=ms(t);t=Clock::now();}
        if(which==dense1||which==dense4){
            grouped_values(x,h,group,out,prob);
            for(int j=0;j<group;++j){w.kept[h+j]=x.n;w.fallback[h+j]=false;}
        }else{
            float inv[4]={};
            bool full=true;
            for(int j=0;j<group;++j){
                int k=choose(prob+j*x.n,int(x.n),which==strict4?.005f:.10f,
                             w.ids.data()+(h+j)*x.n,inv[j]);
                w.kept[h+j]=k;w.fallback[h+j]=k==int(x.n);
                full=full&&w.fallback[h+j];
            }
            if constexpr(Profile){ph->select+=ms(t);t=Clock::now();}
            if(full)grouped_values(x,h,group,out,prob);
            else for(int j=0;j<group;++j){
                if(w.fallback[h+j])grouped_values(x,h+j,1,out+j*x.dv,prob+j*x.n);
                else selected_values(x,h+j,w.ids.data()+(h+j)*x.n,w.kept[h+j],inv[j],
                                     out+j*x.dv,prob+j*x.n);
            }
        }
        if constexpr(Profile)ph->values+=ms(t);
    }
}
static Diag validate(const Data& x,const Work& w,int h,Method method){
    const float* op=x.o.data()+h*x.dv;
    const float* pp=x.p.data()+h*x.n;
    const float* scores=w.prob.data()+h*x.n;
    const int* ids=w.ids.data()+h*x.n;
    std::vector<float> out(w.out.begin()+h*x.dv,w.out.begin()+(h+1)*x.dv);
    Diag v;v.kept=w.kept[h];v.fallback=w.fallback[h];
    require(v.kept>0&&v.kept<=x.n,"invalid selected count");
    double sum=0;
    for(unsigned i=0;i<x.n;++i){require(pp[i]>=0,"negative graph probability");sum+=pp[i];}
    require(sum>=.995&&sum<=1.005,"invalid graph normalization");
    if(v.kept<x.n){
        double retained=0;
        for(unsigned j=0;j<v.kept;j++){
            require(ids[j]>=0&&ids[j]<int(x.n)&&(!j||ids[j]>ids[j-1]),"invalid selected ids");
            retained+=pp[ids[j]];
        }
        v.mass=retained/sum;
    }
    // guard03 shares the baseline score check via dense03 (checked again in report.py).
    if(method!=guard03)for(unsigned i=0;i<x.n;++i)v.delta_p+=std::abs(scores[i]-pp[i]/sum);
    v.output_err=rel(out,op);v.cosine=cos(out,op);
    require(std::isfinite(v.mass)&&std::isfinite(v.output_err)&&std::isfinite(v.cosine)&&std::isfinite(v.delta_p),"non-finite validation");
    const bool dense=method==dense03||method==dense1||method==dense4;
    v.quality=v.delta_p<=.02&&v.output_err<=(dense?.02:.05)&&v.cosine>=.999&&v.mass>=.98-1e-6;
    return v;
}
void header(){
    std::cout<<"layer,keys,d,dv,ordered,method,head,kept,full_v_fallback,mass,prob_l1,rel_l2,cosine,quality,index_ms,index_bytes,scan_ms,rank_ms,screen_ms,redo_ms,qk_ms,softmax_ms,select_ms,values_ms";
    for(int r=0;r<ROUNDS;r++)std::cout<<",r"<<r<<"_ms";
    std::cout<<'\n';
}
static void run_layer(const Data& x){
    Work w(x);
    auto t=Clock::now(); Index idx(x);double build=ms(t);
    std::array<Stats,METHODS> a{};
    std::array<double,METHODS> cks{};
    for(int m=0;m<METHODS;m++){
        execute(x,idx,Method(m),w);cks[m]=checksum(w);sink04+=cks[m];
    }
    // Deterministic balanced crossover: each method appears twice in each order slot.
    for(int r=0;r<ROUNDS;r++){
        for(int step=0;step<METHODS;step++){
            const int m=(r+(r<METHODS?step:METHODS-1-step))%METHODS;
            const auto start=Clock::now();
            execute(x,idx,Method(m),w);
            a[m].elapsed[r]=ms(start);
            double ck=checksum(w);sink04+=ck;
            require(ck==cks[m],"non-reproducible output");
        }
    }
    for(int m=0;m<METHODS;m++){
        auto& b=a[m]; auto& ph=b.phase;
        for(int r=0;r<PROFILE_ROUNDS;r++){
            execute<true>(x,idx,Method(m),w,&ph);
            double ck=checksum(w);sink04+=ck;
            require(ck==cks[m],"profiling changed output");
        }
        for(int h=0;h<32;h++){
            Diag v=validate(x,w,h,Method(m));
            if(m==guard03){
                v.delta_p=a[dense03].diag[h].delta_p;
                v.quality=v.quality&&a[dense03].diag[h].quality;
            }
            b.diag[h]=v;
            std::cout<<std::setprecision(15)<<x.layer<<','<<x.n<<','<<x.d<<','<<x.dv<<','<<x.ordered<<','<<labels[m]<<','<<h<<','<<v.kept<<','<<v.fallback<<','<<v.mass<<','<<v.delta_p<<','<<v.output_err<<','<<v.cosine<<','<<v.quality<<','<<(m==guard03?build:0)<<','<<(m==guard03?idx.bytes():0);
            for(double z:{ph.old.scan,ph.old.rank,ph.old.screen,ph.old.fallback,ph.qk,ph.soft,ph.select,ph.values+ph.old.values})std::cout<<','<<z/PROFILE_ROUNDS;
            for(double z:b.elapsed)std::cout<<','<<z;
            std::cout<<'\n';
        }
    }
}
static void test_all(){
    self();
    for(bool planted:{false,true}){
        Data x=synth(planted);Index idx(x);Work w(x);
        for(int m=0;m<METHODS;m++){
            Phase p{};execute<true>(x,idx,Method(m),w,&p);
            for(int h=0;h<32;h++){
                const Diag v=validate(x,w,h,Method(m));
                if(m!=adaptive4)require(v.quality,"fixture mismatch");
                if(m==strict4||m==adaptive4)require(v.fallback!=planted,"unexpected V routing");
            }
        }
        // Selected ids must be independent of p and o, including when ordering is unknown.
        x.ordered=0;execute(x,idx,strict4,w);auto ids=w.ids;auto out=w.out;
        std::fill(x.p.begin(),x.p.end(),0.0f);std::fill(x.o.begin(),x.o.end(),42.f);
        execute(x,idx,strict4,w);require(ids==w.ids&&out==w.out,"oracle dependence");
    }
    std::vector<float> a(2000,0); a[17]=.99f; a[500]=.01f;
    int ids[2000];float inv=0;
    require(choose(a.data(),2000,.005f,ids,inv)==2&&ids[0]==17&&ids[1]==500,"kept ids");
    // Small but numerous weights can violate the budget in the aggressive variant.
    std::fill(a.begin(),a.end(),.04f/1999);a[0]=.96f;
    require(choose(a.data(),2000,.10f,ids,inv)==2000,"mass guard failed");
    // V cancellation must fail even with high mass.
    auto x=synth(true);Work w(x);Index idx(x);execute(x,idx,strict4,w);
    std::fill_n(x.o.data(),x.dv,0.0f);require(!validate(x,w,0,strict4).quality,"zero-reference accepted");
    std::cout<<"SELF_TEST_OK: grouped dense, two V policies, fallback, no oracle, cancellation check\n";
}
} // namespace
int main(int argc,char** argv){
    try {
        if(argc==2&&std::string(argv[1])=="--self-test"){test_all();return 0;}
        if(argc==2&&std::string(argv[1])=="--synthetic"){
            header();for(int i=0;i<2;i++){auto x=synth(i==1);x.layer=i;run_layer(x);}return 0;
        }
        require(argc==7,"expected six v0.3 snapshots");
        std::set<unsigned> layers{0,1,3,24,25,51};
        header();
        for(int i=1;i<argc;i++){
            Data x=load(argv[i]);require(layers.erase(x.layer)==1,"wrong or duplicate layer");
            run_layer(x);
        }
        require(layers.empty(),"incomplete layer set");
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<'\n';return 2;}
}
