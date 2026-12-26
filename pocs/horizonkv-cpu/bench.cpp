// SPDX-License-Identifier: MIT
// Independent CPU microbenchmark inspired by HorizonKV's DC-Box design.
// No llama.cpp runtime, model weights, SSD offload, or quantization here.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int D = 128, B = 16, Q = 16, HOT = 512, SINK = 4, TOP = 32, BLOCKS = 64;
using clock_t_ = std::chrono::steady_clock;
using Vec = std::array<float, D>;
using Out = std::array<double, D>;
const float scale = 1.0f / std::sqrt(float(D));
struct Score { int id; float s; };
struct Box { Vec lo, hi, mid; };
struct Data {
    int n;
    std::vector<Vec> k, v;
    std::array<Vec, Q> q;
    std::vector<Box> boxes;
    double index_ms = 0;
};
struct Result {
    Out y{};
    std::vector<Score> cold;
    std::vector<int> selected;
    int scanned = 0;
    bool fallback = false;
    double mass_lower = 0;
};
static double elapsed(clock_t_::time_point then) {
    return std::chrono::duration<double, std::milli>(clock_t_::now() - then).count();
}
static float reduce(__m256 a) {
    alignas(32) float w[8]; _mm256_store_ps(w, a);
    float s = 0; for (float x : w) s += x; return s;
}
static float dot(const Vec &a, const Vec &b) {
    __m256 acc = _mm256_setzero_ps();
    for (int j=0; j<D; j+=8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.data()+j), _mm256_loadu_ps(b.data()+j), acc);
    return reduce(acc)*scale;
}
static float upper(const Vec &q, const Box &b) {
    __m256 acc = _mm256_setzero_ps();
    for (int j=0; j<D; j+=8) {
        auto x = _mm256_loadu_ps(q.data()+j);
        auto lo = _mm256_loadu_ps(b.lo.data()+j), hi = _mm256_loadu_ps(b.hi.data()+j);
        auto p = _mm256_max_ps(_mm256_mul_ps(x, lo), _mm256_mul_ps(x, hi));
        acc = _mm256_add_ps(acc,p);
    }
    return reduce(acc)*scale;
}
static bool better(const Score &a,const Score &b) {
    return a.s > b.s || (a.s == b.s && a.id < b.id);
}
static void take_top(std::vector<Score> &x, int k) {
    if (int(x.size())>k) { std::nth_element(x.begin(),x.begin()+k,x.end(),better); x.resize(k); }
    std::sort(x.begin(),x.end(),better);
}
static void make_index(Data &a) {
    auto t=clock_t_::now(); a.boxes.resize(a.n/B);
    for(int b=0;b<a.n/B;++b) {
        auto &z=a.boxes[b]; z.lo=z.hi=a.k[b*B];
        for(int i=1;i<B;++i) for(int j=0;j<D;++j) {
            float x=a.k[b*B+i][j];
            z.lo[j]=std::min(z.lo[j],x); z.hi[j]=std::max(z.hi[j],x);
        }
        for(int j=0;j<D;++j) z.mid[j]=(z.lo[j]+z.hi[j])*0.5f;
    }
    a.index_ms=elapsed(t);
}
static Data dataset(int n,bool planted) {
    std::mt19937 rng(123456u+unsigned(n));
    std::normal_distribution<float> norm(0,1);
    Data a; a.n=n; a.k.resize(n); a.v.resize(n);
    for(auto &row:a.k) for(float &x:row)x=norm(rng);
    for(auto &row:a.v) for(float &x:row)x=norm(rng);
    for(auto &row:a.q) for(float &x:row)x=norm(rng);
    if(planted) {
        // Put one strong, old key per query, far from the recent window.
        for(int h=0;h<Q;++h) {
            int p=(h+1)*(n-HOT)/(Q+1);
            for(int j=0;j<D;++j) a.k[p][j]=2.0f*a.q[h][j];
        }
    }
    make_index(a); return a;
}
static Out attention(const Data &a,const std::vector<Score> &s) {
    if(s.empty())throw std::runtime_error("empty attention");
    float mx=-std::numeric_limits<float>::infinity();
    for(auto &r:s)mx=std::max(mx,r.s);
    Out out{}; double den=0;
    for(auto &r:s) {
        double w=std::exp(double(r.s-mx)); den+=w;
        for(int j=0;j<D;++j)out[j]+=w*a.v[r.id][j];
    }
    for(double &x:out)x/=den;
    return out;
}
static Result full(const Data &a,const Vec &q) {
    Result r; std::vector<Score> s; s.reserve(a.n);
    for(int i=0;i<a.n;++i)s.push_back({i,dot(q,a.k[i])});
    r.y=attention(a,s); r.scanned=a.n; return r;
}
static Result sparse(const Data &a,const Vec &q,bool boxes,int budget=BLOCKS) {
    const int limit=a.n-HOT;
    std::vector<int> bs;
    if(boxes) {
        std::vector<Score> ub,mid;
        for(int b=0;b<limit/B;++b) {
            ub.push_back({b,upper(q,a.boxes[b])});
            mid.push_back({b,dot(q,a.boxes[b].mid)});
        }
        take_top(ub,budget); take_top(mid,budget);
        for(auto &x:ub)bs.push_back(x.id);
        for(auto &x:mid)bs.push_back(x.id);
        std::sort(bs.begin(),bs.end()); bs.erase(std::unique(bs.begin(),bs.end()),bs.end());
    } else {
        bs.resize(limit/B); std::iota(bs.begin(),bs.end(),0);
    }
    Result r;
    r.cold.reserve(bs.size()*B);
    for(int b:bs)for(int i=b*B;i<(b+1)*B;++i)
        if(i>=SINK)r.cold.push_back({i,dot(q,a.k[i])});
    r.scanned=int(r.cold.size());
    take_top(r.cold,TOP);
    // Expand the same cold top-K neighbors in both methods.
    for(auto &x:r.cold)for(int d=-1;d<=4;++d) {
        int i=x.id+d; if(i>=SINK && i<limit)r.selected.push_back(i);
    }
    for(int i=0;i<SINK;++i)r.selected.push_back(i);
    for(int i=limit;i<a.n;++i)r.selected.push_back(i);
    std::sort(r.selected.begin(),r.selected.end());
    r.selected.erase(std::unique(r.selected.begin(),r.selected.end()),r.selected.end());
    std::vector<Score> s; s.reserve(r.selected.size());
    for(int i:r.selected)s.push_back({i,dot(q,a.k[i])});
    r.y=attention(a,s); return r;
}
// Conservative omitted-softmax estimate; deliberately experimental floating-point
// margin, not a proof of full-model equivalence. Fall back when in doubt.
static Result guarded(const Data &a,const Vec &q) {
    auto r=sparse(a,q,true);
    std::vector<float> kept; kept.reserve(r.selected.size());
    for(int i:r.selected)kept.push_back(dot(q,a.k[i]));
    float mx=*std::max_element(kept.begin(),kept.end());
    double den=0,omitted=0;
    for(float x:kept)den+=std::exp(double(x-mx));
    size_t pos=0;
    for(int b=0;b<(a.n-HOT)/B;++b) {
        int nselected=0;
        while(pos<r.selected.size() && r.selected[pos]<(b+1)*B) { ++nselected; ++pos; }
        if(nselected<B) {
            float u=upper(q,a.boxes[b]);
            double padded=double(u)+1e-4*std::max(1.0,std::abs(double(u)));
            omitted+=(B-nselected)*std::exp(padded-double(mx));
        }
    }
    r.mass_lower=den/(den+omitted);
    if(!std::isfinite(r.mass_lower) || r.mass_lower<.98) {
        r.y=full(a,q).y;
        r.fallback=true;
    }
    return r;
}
struct Quality {
    double cosine=0,rel=0,mass=0,recall=0;
};
static Quality quality(const Data &a,const Vec &q,const Result &f,const Result &r,const Result &top) {
    Quality z; double xy=0,xx=0,yy=0,err=0;
    for(int j=0;j<D;++j) {
        double x=f.y[j],y=r.y[j]; xy+=x*y; xx+=x*x; yy+=y*y; err+=(x-y)*(x-y);
    }
    z.cosine=xy/std::sqrt(std::max(1e-30,xx*yy));
    z.rel=std::sqrt(err/std::max(xx,1e-30));
    std::vector<float> s(a.n);
    for(int i=0;i<a.n;++i)s[i]=dot(q,a.k[i]);
    float mx=*std::max_element(s.begin(),s.end()); double den=0,num=0;
    for(float x:s)den+=std::exp(double(x-mx));
    for(int i:r.selected)num+=std::exp(double(s[i]-mx));
    z.mass=num/den;
    int hits=0;
    for(auto &x:top.cold)
        if(std::any_of(r.cold.begin(),r.cold.end(),[&](const Score &y){return y.id==x.id;}))++hits;
    z.recall=double(hits)/top.cold.size();
    return z;
}
static void verify(const Data &a) {
    for(const auto &q:a.q)for(int b=0;b<a.n/B;++b) {
        float u=upper(q,a.boxes[b]);
        for(int i=b*B;i<(b+1)*B;++i)
            if(dot(q,a.k[i])>u+1e-4f*std::max(1.f,std::abs(u)))throw std::runtime_error("box bound underestimates");
    }
    auto x=sparse(a,a.q[0],false), y=sparse(a,a.q[0],true,a.n/B);
    if(x.selected!=y.selected || x.y!=y.y)throw std::runtime_error("all-block parity failed");
}
static double median(std::vector<double> a) {
    std::sort(a.begin(),a.end()); return a[a.size()/2];
}
static volatile double checksum=0;
static void run(int n,bool planted,int reps) {
    Data a=dataset(n,planted); verify(a);
    std::array<std::vector<double>,4> times;
    auto bench=[&](int m){
        auto t=clock_t_::now();
        double check=0;
        for(auto &q:a.q) {
            auto r=m==0?full(a,q):(m==3?guarded(a,q):sparse(a,q,m==2));
            check+=r.y[0];
        }
        double ms=elapsed(t); checksum=check; return ms;
    };
    for(int m=0;m<4;++m)bench(m);
    for(int i=0;i<reps;++i)for(int j=0;j<4;++j) {
        int m=(i+j)%4; times[m].push_back(bench(m));
    }
    double min_mass=1,min_cos=1,max_rel=0,min_recall=1,mean_recall=0,scan=0,mean_mass=0,min_top_mass=1;
    int needle_full=0,needle_box=0, fallback=0;
    double min_guard_mass=1, min_guard_cos=1, max_guard_rel=0;
    for(int h=0;h<Q;++h) {
        const auto &q=a.q[h]; auto f=full(a,q), exact=sparse(a,q,false), box=sparse(a,q,true);
        auto z=quality(a,q,f,box,exact), zd=quality(a,q,f,exact,exact);
        auto g=guarded(a,q);
        if(g.fallback) {
            ++fallback;
            if(g.y!=f.y)throw std::runtime_error("guard fallback parity failed");
        } else {
            if(g.mass_lower>z.mass+1e-6)throw std::runtime_error("guard mass bound failed");
            min_guard_mass=std::min(min_guard_mass,z.mass);
            min_guard_cos=std::min(min_guard_cos,z.cosine);
            max_guard_rel=std::max(max_guard_rel,z.rel);
        }
        min_mass=std::min(min_mass,z.mass); min_cos=std::min(min_cos,z.cosine);
        max_rel=std::max(max_rel,z.rel); min_recall=std::min(min_recall,z.recall);
        mean_recall+=z.recall/Q; mean_mass+=z.mass/Q; scan+=double(box.scanned)/Q;
        min_top_mass=std::min(min_top_mass,zd.mass);
        if(planted) {
            int p=(h+1)*(n-HOT)/(Q+1);
            if(std::any_of(exact.cold.begin(),exact.cold.end(),[&](auto &x){return x.id==p;}))++needle_full;
            if(std::binary_search(box.selected.begin(),box.selected.end(),p))++needle_box;
        }
    }
    double f=median(times[0]),t=median(times[1]),b=median(times[2]),g=median(times[3]);
    bool pass=min_mass>=.98 && min_cos>=.99 && max_rel<=.10 && min_recall>=.95 && f/b>=1.20;
    std::cout<<std::fixed<<std::setprecision(6)
        <<n<<","<<(planted?"planted":"diffuse")<<","<<Q<<","<<reps<<","
        <<a.index_ms<<","<<a.boxes.size()*sizeof(Box)<<","<<2*a.k.size()*sizeof(Vec)<<","
        <<f<<","<<t<<","<<b<<","<<f/b<<","<<t/b<<","<<scan<<","
        <<mean_recall<<","<<min_recall<<","<<mean_mass<<","<<min_mass<<","<<min_top_mass<<","
        <<min_cos<<","<<max_rel<<","<<needle_full<<","<<needle_box<<","<<g<<","<<f/g<<","<<fallback<<","<<min_guard_mass<<","<<min_guard_cos<<","<<max_guard_rel<<","<<(pass?"MICRO_PASS":"NO_PASS")<<"\n"<<std::flush;
}
int main(int argc,char **argv) {
    try{
        if(argc==2 && std::string(argv[1])=="--self-test") {
            Data a=dataset(4096,false);verify(a);
            a=dataset(4096,true);verify(a);
            std::cout<<"SELF_TEST_OK\n";return 0;
        }
        int n=0,reps=3;
        if(argc>=2)n=std::stoi(argv[1]);
        if(argc>=3)reps=std::stoi(argv[2]);
        if(argc>3 || (n!=0 && n!=4096 && n!=16384 && n!=65536) || reps<3 || reps>9)
            throw std::runtime_error("usage: bench [0|4096|16384|65536] [3..9]");
        std::cout<<"tokens,distribution,query_heads,repetitions,index_build_ms,index_bytes,kv_bytes,full_ms,exact_topk_ms,box_topk_ms,speedup_vs_full,speedup_vs_exact,mean_cold_keys_scanned,mean_topk_recall,min_topk_recall,mean_softmax_mass,min_softmax_mass,min_exact_topk_mass,min_cosine,max_rel_l2,planted_in_exact_topk,planted_in_box_selection,guarded_ms,guarded_speedup_vs_full,guarded_fallback_heads,guarded_min_mass,guarded_min_cosine,guarded_max_rel_l2,gate\n"<<std::flush;
        for(int k:{4096,16384,65536})if(!n || k==n)for(bool planted:{false,true})run(k,planted,reps);
        return 0;
    }catch(const std::exception &e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 2;}
}
