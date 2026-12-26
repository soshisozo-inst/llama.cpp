// SPDX-License-Identifier: MIT
// Offline b13604 CPU graph replay. One visible query. No model loads.
#include "input.h"
#include "dense4.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <sched.h>
#include <array>
#include <memory>
#include <cstdlib>
#include <type_traits>

namespace {
constexpr int heads=32, rounds=12, methods=4;
constexpr int layers[]={0,1,3,24,25,51};
constexpr const char* names[]={"ggml","flash","reshape","dense4"};
static_assert(std::is_same<ggml_fp16_t,uint16_t>::value);

std::vector<int> thread_counts() {
    cpu_set_t cpus;
    require(sched_getaffinity(0,sizeof(cpus),&cpus)==0,"no affinity information");
    int cap=std::min(6, CPU_COUNT(&cpus));
    const char *s=std::getenv("HKV_MAX_THREADS");
    if(s) {
        require(s[0]>='1' && s[0]<='6' && !s[1],"bad thread limit");
        cap=std::min(cap,s[0]-'0');
    }
    require(cap>0,"no CPUs");
    std::vector<int> result={1,std::min(4,cap),cap};
    result.erase(std::unique(result.begin(),result.end()),result.end());
    return result;
}

// A deterministic fixture with FP16-exact K/V. The reference never calls ggml.
Data fixture(unsigned layer,unsigned n,unsigned d,unsigned dv) {
    Data x{layer,n,d,dv,heads,2,1,float(1/std::sqrt(double(d))),{},{},{},{},{}};
    std::mt19937 gen(81023+layer);
    auto sample=[&](){return float(int(gen()%513)-256)/128;};
    x.q.resize(heads*d); x.k.resize(2*n*d); x.v.resize(2*n*dv);
    for(float &q:x.q) q=sample()*.417f;
    for(float &k:x.k) k=sample();
    for(float &v:x.v) v=sample();
    if(layer==1) {
        for(unsigned g=0;g<2;g++) {
            for(unsigned j=0;j<d;j++) {
                const float sign=sample()>0?1.f:-1.f;
                x.k[(g*n+n/2)*d+j]=sign*3.f;
                for(unsigned h=g*16;h<g*16+16;h++) x.q[h*d+j]+=sign*.41f;
            }
        }
    }
    x.p.resize(heads*n); x.o.resize(heads*dv);
    std::vector<double> scores(n),out(dv);
    for(int h=0;h<heads;h++) {
        const unsigned off=h/16*n;
        for(unsigned i=0;i<n;i++) {
            double sum=0;
            for(unsigned j=0;j<d;j++) sum+=double(x.q[h*d+j])*x.k[(off+i)*d+j];
            scores[i]=sum*x.scale;
        }
        const auto mx=*std::max_element(scores.begin(),scores.end());
        double total=0;
        for(auto &s:scores) total+=(s=std::exp(s-mx));
        std::fill(out.begin(),out.end(),0.);
        for(unsigned i=0;i<n;i++) {
            const double p=scores[i]/total;
            x.p[h*n+i]=float(p);
            for(unsigned j=0;j<dv;j++) out[j]+=p*x.v[(off+i)*dv+j];
        }
        std::copy(out.begin(),out.end(),x.o.begin()+h*dv);
    }
    return x;
}

struct Tile {
    int n,d,dv;
    float scale;
    // Head-indexed scratch lets the validation pass inspect all probabilities.
    std::vector<float> probs;
};
void tiled(ggml_tensor *dst,int ith,int nth,void *user) {
    Tile &s=*static_cast<Tile*>(user);
    const auto *q=static_cast<const float*>(dst->src[0]->data);
    const auto *k=static_cast<const uint16_t*>(dst->src[1]->data);
    const auto *v=static_cast<const uint16_t*>(dst->src[2]->data);
    auto *out=static_cast<float*>(dst->data);
    for(int tile=ith;tile<8;tile+=nth) {
        const int h=4*tile, off=(h/16)*s.n;
        hkv_dense4(q+h*s.d,k+off*s.d,v+off*s.dv,s.n,s.d,s.dv,s.scale,
                   out+h*s.dv,s.probs.data()+h*s.n);
    }
}

struct Metrics {
    std::array<bool,heads> failed{};
    double l2=0,cosine=1,l1=-1;
    int passed() const {return std::count(failed.begin(),failed.end(),false);}
    void check(const Data &x,const float *out,const float *p) {
        for(int h=0;h<heads;h++) {
            double err=0,aa=0,bb=0,ab=0;
            for(unsigned i=h*x.dv;i<(h+1)*x.dv;i++) {
                const double a=x.o[i],b=out[i];
                aa+=a*a; bb+=b*b; ab+=a*b; err+=(a-b)*(a-b);
            }
            require(aa>0 && std::isfinite(aa+bb+ab+err),"invalid output or reference");
            const double rel=std::sqrt(err/aa);
            const double cs=bb==0?0:std::clamp(ab/std::sqrt(aa*bb),-1.,1.);
            l2=std::max(l2,rel);cosine=std::min(cosine,cs);
            double delta=0;
            if(p) {
                double sum=0;
                for(unsigned i=h*x.n;i<(h+1)*x.n;i++) {
                    require(x.p[i]>=0 && p[i]>=0 && std::isfinite(p[i]),"bad probability");
                    sum+=x.p[i];
                }
                require(sum>=.995 && sum<=1.005,"bad probability sum");
                for(unsigned i=h*x.n;i<(h+1)*x.n;i++) delta+=std::abs(p[i]-x.p[i]/sum);
                l1=std::max(l1,delta);
            }
            failed[h]=failed[h] || rel>.02 || cs<.999 || delta>.02;
        }
    }
};

struct Graph {
    ggml_cgraph *graph=nullptr;
    ggml_cplan plan{};
    ggml_tensor *out=nullptr;
    const float *p=nullptr;
    std::vector<uint8_t> work;
    Metrics errors;
    std::array<double,rounds> times{};
    void prepare(ggml_context *ctx,ggml_threadpool_t pool,int nt) {
        graph=ggml_new_graph_custom(ctx,64,false);
        ggml_build_forward_expand(graph,out);
        plan=ggml_graph_plan(graph,nt,pool);
        require(plan.n_threads==nt,"unexpected ggml thread plan");
        work.resize(plan.work_size+64);
        plan.work_data=reinterpret_cast<uint8_t*>((uintptr_t(work.data())+63)&~uintptr_t(63));
    }
    void run(const Data &x,int r) {
        const auto start=Clock::now();
        const auto status=ggml_graph_compute(graph,&plan);
        const double elapsed=ms(start);
        require(status==GGML_STATUS_SUCCESS,"graph compute failed");
        if(r>=0) times[r]=elapsed;
        errors.check(x,static_cast<const float*>(out->data),p);
    }
};
double pack(const std::vector<float> &in,ggml_tensor *dst) {
    auto *ptr=static_cast<ggml_fp16_t*>(dst->data);
    ggml_fp32_to_fp16_row(in.data(),ptr,in.size());
    double delta=0;
    for(size_t i=0;i<in.size();i++) {
        const float f=ggml_fp16_to_fp32(ptr[i]);
        require(std::isfinite(f),"non-finite packed KV");
        delta=std::max(delta,std::abs(double(in[i])-f));
    }
    return delta;
}

void compare(const Data &x,int nt,ggml_threadpool_t pool,bool test) {
    const int n=x.n,d=x.d,dv=x.dv;
    const size_t arena=8*1024*1024 + size_t(2)*n*(d+2*dv)*2 + size_t(n)*heads*4*4;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> hold(ggml_init({arena,nullptr,false}),ggml_free);
    auto *ctx=hold.get();
    require(ctx!=nullptr,"ggml allocation failed");
    auto *q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,1,heads,1);
    auto *k=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,d,n,2,1);
    auto *v=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,dv,n,2,1);
    auto *vt=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,n,dv,2,1);
    std::memcpy(q->data,x.q.data(),x.q.size()*sizeof(float));
    const double dk=pack(x.k,k),dv_err=pack(x.v,v),delta=std::max(dk,dv_err);
    auto *vtdata=static_cast<uint16_t*>(vt->data);
    auto *vdata=static_cast<const uint16_t*>(v->data);
    for(int g=0;g<2;g++) for(int i=0;i<n;i++) for(int j=0;j<dv;j++)
        vtdata[(g*dv+j)*n+i]=vdata[(g*n+i)*dv+j];

    Tile tile{n,d,dv,x.scale,std::vector<float>(heads*n)};
    Graph graph[methods];
    for(int m:{0,2}) {
        auto *kq=ggml_mul_mat(ctx,k,q);
        require(ggml_prec_set_acc(kq,GGML_PREC_BF16),"cannot set KQ precision");
        // For one query, view the 32 heads as 32 independent softmax rows.
        auto *src=m==2?ggml_reshape_2d(ctx,kq,n,heads):kq;
        auto *p=ggml_soft_max_ext(ctx,src,nullptr,x.scale,0.f);
        graph[m].p=static_cast<float*>(p->data);
        if(m==2) p=ggml_reshape_4d(ctx,p,n,1,heads,1);
        graph[m].out=ggml_mul_mat(ctx,vt,p);
    }
    graph[1].out=ggml_flash_attn_ext(ctx,q,k,v,nullptr,x.scale,0.f,0.f);
    require(ggml_prec_set_acc(graph[1].out,GGML_PREC_F32),"cannot set FA precision");
    ggml_tensor *args[]={q,k,v};
    graph[3].out=ggml_custom_4d(ctx,GGML_TYPE_F32,dv,heads,1,1,args,3,tiled,GGML_N_TASKS_MAX,&tile);
    graph[3].p=tile.probs.data();

    for(auto &g:graph) {
        require(g.out->type==GGML_TYPE_F32 && ggml_nelements(g.out)==dv*heads &&
                ggml_is_contiguous(g.out),"unexpected output layout");
        g.prepare(ctx,pool,nt);
        g.run(x,-1);
    }
    // Williams design: balance order and immediate predecessors within each block.
    constexpr int order[4][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    for(int r=0;r<(test?2:rounds);r++)
        for(int m:order[(r+x.layer)%4]) graph[m].run(x,r);
    for(int m=0;m<methods;m++) {
        auto &g=graph[m];auto &e=g.errors;
        if(test) {
            if(e.passed()!=heads || delta!=0) {
                std::cerr<<names[m]<<" nt="<<nt<<" L2="<<e.l2<<" cos="<<e.cosine<<" L1="<<e.l1<<"\n";
                throw std::runtime_error("synthetic reference mismatch");
            }
            continue;
        }
        const auto scratch=g.plan.work_size+(m==3?tile.probs.size()*sizeof(float):0);
        std::cout<<x.layer<<','<<n<<','<<d<<','<<dv<<','<<nt<<','<<names[m]<<','
                 <<e.passed()<<','<<e.l2<<','<<e.cosine<<','<<e.l1<<','<<delta<<','<<scratch;
        for(double t:g.times) std::cout<<','<<t;
        std::cout<<'\n';
    }
    std::cout.flush();
}
} // namespace

int main(int argc,char **argv) {
    try {
        const bool test=argc==2&&std::string(argv[1])=="--self-test";
        const bool synthetic=argc==2&&std::string(argv[1])=="--synthetic";
        require(test||synthetic||argc==7,"expected --self-test, --synthetic or six .hkv files");
        ggml_cpu_init();
        const auto counts=thread_counts();
        std::vector<Data> data;
        if(test) {
            data.push_back(fixture(0,127,64,64));
            data.push_back(fixture(1,513,128,128));
            data.push_back(fixture(0,2000,128,128));
        } else if(synthetic) {
            for(unsigned i:{0,1}) data.push_back(fixture(i,2000,128,128));
        } else {
            for(int i=0;i<6;i++) {
                data.push_back(load(argv[i+1]));
                const auto &x=data.back();
                require(x.layer==unsigned(layers[i]) && x.n<=4000,"wrong layer order or length");
            }
        }
        if(!test) {
            std::cout<<std::setprecision(17)<<"layer,n,d,dv,threads,method,pass_heads,max_rel_l2,min_cosine,max_prob_l1,max_pack_delta,work_bytes";
            for(int r=0;r<rounds;r++) std::cout<<",r"<<r<<"_ms";
            std::cout<<'\n';
        }
        for(int nt:counts) {
            auto params=ggml_threadpool_params_default(nt);
            std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(
                ggml_threadpool_new(&params),ggml_threadpool_free);
            require(pool.get()!=nullptr,"threadpool unavailable");
            for(const auto &x:data) compare(x,nt,pool.get(),test);
        }
        if(test) std::cout<<"SELF_TEST_OK ggml flash reshape dense4 / 3 FP64 fixtures / threads 1.."<<counts.back()<<" (selected)\n";
        return 0;
    } catch(const std::exception &e) {
        std::cerr<<"Replay failed: "<<e.what()<<'\n';return 2;
    }
}
