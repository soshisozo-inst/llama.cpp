// SPDX-License-Identifier: MIT
// v0.3 kernels, input parser and fixtures. Extra timers are enabled only for a separate profile.
#pragma once
// No inference graph changes. Single-thread only, no model load.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Data {
 uint32_t layer,n,d,dv,hq,hk,ordered;
 float scale;
 std::vector<float> q,k,v,p,o;
};
static void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
template <class T> static void read(std::ifstream& f,T& x){f.read(reinterpret_cast<char*>(&x),sizeof(x));require(bool(f),"truncated header");}
static void read_vec(std::ifstream& f,std::vector<float>& x,size_t n){
 x.resize(n);f.read(reinterpret_cast<char*>(x.data()),n*4);require(bool(f),"truncated data");
 require(std::all_of(x.begin(),x.end(),[](float a){return std::isfinite(a)&&std::abs(a)<1e6f;}),"invalid float");
}
static Data load(const std::string& file){
 std::ifstream f(file,std::ios::binary);require(bool(f),"cannot open replay");char m[8];f.read(m,8);
 require(f&&std::memcmp(m,"HKV030\0\0",8)==0,"bad magic");Data x{};
 read(f,x.layer);read(f,x.n);read(f,x.d);read(f,x.dv);read(f,x.hq);read(f,x.hk);read(f,x.ordered);read(f,x.scale);
 require(x.layer<52&&x.n>=1&&x.n<=4096&&x.d>=32&&x.d<=512&&x.d%32==0&&x.dv>=1&&x.dv<=512&&x.hq==32&&x.hk==2&&x.ordered<=1&&std::isfinite(x.scale)&&std::abs(x.scale-1/std::sqrt(double(x.d)))<1e-6,"bad dimensions");
 read_vec(f,x.q,size_t(x.hq)*x.d);read_vec(f,x.k,size_t(x.hk)*x.n*x.d);read_vec(f,x.v,size_t(x.hk)*x.n*x.dv);
 read_vec(f,x.p,size_t(x.hq)*x.n);read_vec(f,x.o,size_t(x.hq)*x.dv);
 require(f.peek()==std::char_traits<char>::eof(),"trailing bytes");return x;
}
static float dot(const float* a,const float* b,int n){
 __m256 sum=_mm256_setzero_ps();
 for(int i=0;i<n;i+=8)sum=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),sum);
 alignas(32) float s[8];_mm256_store_ps(s,sum);return std::accumulate(s,s+8,0.f);
}
static void axpy(float* a,const float* b,float w,int n){
 auto ww=_mm256_set1_ps(w);int i=0;
 for(;i+8<=n;i+=8)_mm256_storeu_ps(a+i,_mm256_fmadd_ps(ww,_mm256_loadu_ps(b+i),_mm256_loadu_ps(a+i)));
 for(;i<n;++i)a[i]+=w*b[i];
}
struct Quant{double scale,norm,err,hatnorm;int sum;};
static Quant quant(const float* p,int8_t* dest,int n){
 double mx=0;for(int i=0;i<n;i++)mx=std::max(mx,std::abs(double(p[i])));
 Quant z{mx?mx/63.:1.,0,0,0,0};
 for(int i=0;i<n;i++){int j=int(std::lround(double(p[i])/z.scale));j=std::max(-63,std::min(63,j));dest[i]=int8_t(j);z.sum+=j;double h=j*z.scale;z.norm+=double(p[i])*p[i];z.err+=(p[i]-h)*(p[i]-h);z.hatnorm+=h*h;}
 z.norm=std::sqrt(z.norm);z.err=std::sqrt(z.err);z.hatnorm=std::sqrt(z.hatnorm);return z;
}
static int idot(const uint8_t* a,const int8_t* b,int n,int sum_b){
 // [-63,63] key and shifted [1,127] query: maddubs never saturates int16.
 __m256i acc=_mm256_setzero_si256(),one=_mm256_set1_epi16(1);
 for(int i=0;i<n;i+=32){auto ab=_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+i)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i)));acc=_mm256_add_epi32(acc,_mm256_madd_epi16(ab,one));}
 alignas(32) int32_t s[8];_mm256_store_si256(reinterpret_cast<__m256i*>(s),acc);
 return std::accumulate(s,s+8,0)-64*sum_b;
}
struct Index{
 std::vector<int8_t> k;std::vector<Quant> meta;
 explicit Index(const Data& x):k(x.k.size()),meta(size_t(x.hk)*x.n){for(size_t i=0;i<meta.size();i++)meta[i]=quant(x.k.data()+i*x.d,k.data()+i*x.d,x.d);}
 size_t bytes()const{return k.size()+meta.size()*sizeof(Quant);}
};
struct Res{std::vector<float> out;std::vector<double> probs;std::vector<int> ids;double bound=0;bool fallback=false;};
static Res attn(const Data& x,int h,const std::vector<int>& ids){
 int g=h/(x.hq/x.hk);const float* q=x.q.data()+size_t(h)*x.d;
 Res r;r.ids=ids;r.out.assign(x.dv,0);r.probs.resize(ids.size());double mx=-INFINITY;
 for(size_t i=0;i<ids.size();i++){auto z=double(dot(q,x.k.data()+(size_t(g)*x.n+ids[i])*x.d,x.d))*x.scale;r.probs[i]=z;mx=std::max(mx,z);}
 double sum=0;for(auto& p:r.probs){p=std::exp(p-mx);sum+=p;}
 for(size_t i=0;i<ids.size();i++){r.probs[i]/=sum;axpy(r.out.data(),x.v.data()+(size_t(g)*x.n+ids[i])*x.dv,float(r.probs[i]),x.dv);}
 return r;
}
struct OldPhase {double scan=0, rank=0, screen=0, fallback=0, values=0;};
template<bool Profile=false>
static Res filter(const Data& x,const Index& idx,int h,const std::vector<int>& all,bool guard,OldPhase* st=nullptr){
 Clock::time_point t{};
 if constexpr(Profile)t=Clock::now();
 if(!x.ordered||x.n<1032){Res r=attn(x,h,all);r.fallback=true;r.bound=1;if constexpr(Profile)st->fallback+=ms(t);return r;}
 int g=h/(x.hq/x.hk);
 const float* q=x.q.data()+size_t(h)*x.d;
 std::vector<int8_t> qs(x.d);Quant qm=quant(q,qs.data(),x.d);
 std::vector<uint8_t> qu(x.d);for(unsigned j=0;j<x.d;j++)qu[j]=uint8_t(int(qs[j])+64);
 // Mandatory first 4 + last 512. Keep at most half; 256 cold budget.
 const int start=4,end=int(x.n)-512,budget=std::min({256,end-start,int(x.n/2)-516});
 if(budget<=0){Res r=attn(x,h,all);r.fallback=true;r.bound=1;if constexpr(Profile)st->fallback+=ms(t);return r;}
 struct Score{double approx,upper;int id;};std::vector<Score> scores;scores.reserve(end-start);
 for(int i=start;i<end;i++){
  size_t j=size_t(g)*x.n+i;const auto& km=idx.meta[j];
  double a=idot(qu.data(),idx.k.data()+j*x.d,x.d,km.sum)*qm.scale*km.scale*x.scale;
  // Cauchy-Schwarz on quantization residual; plus conservative FP allowance.
  // Bound is for this packed-F32 mathematical dot, not arbitrary engine rounding.
  double err=(qm.norm*km.err+qm.err*km.hatnorm)*x.scale;
  double fp=0.001+2e-4*qm.norm*km.norm*x.scale;
  scores.push_back({a,a+err+fp,i});
 }
 if constexpr(Profile){st->scan+=ms(t);t=Clock::now();}
 auto cmp=[](const Score& a,const Score& b){return a.approx>b.approx||(a.approx==b.approx&&a.id<b.id);};
 if(budget<int(scores.size()))std::nth_element(scores.begin(),scores.begin()+budget,scores.end(),cmp);
 std::vector<int> ids;ids.reserve(516+budget);
 for(int i=0;i<start;i++)ids.push_back(i);
 for(int i=0;i<budget;i++)ids.push_back(scores[i].id);
 for(int i=end;i<int(x.n);i++)ids.push_back(i);
 std::sort(ids.begin(),ids.end());
 if constexpr(Profile){st->rank+=ms(t);t=Clock::now();}
 // Compute selected exact score once; use it for stable conservative retained-mass bound.
 // Candidate ranking uses only compressed K. No oracle information here.
 std::vector<double> logits;logits.reserve(ids.size());
 double hi=-INFINITY;const double scale=x.scale;double lower_max=-INFINITY;
 for(int i:ids){
  size_t j=size_t(g)*x.n+i;
  double a=double(dot(q,x.k.data()+j*x.d,x.d))*scale;
  double eps=.001+2e-4*qm.norm*idx.meta[j].norm*scale;
  logits.push_back(a);hi=std::max(hi,a);lower_max=std::max(lower_max,a-eps);
 }
 double denom_ref=lower_max;
 for(size_t i=budget;i<scores.size();i++)denom_ref=std::max(denom_ref,scores[i].upper);
 double lo=0,up=0;
 for(size_t j=0;j<ids.size();j++){
  const auto& km=idx.meta[size_t(g)*x.n+ids[j]];
  lo+=std::exp(logits[j]-(.001+2e-4*qm.norm*km.norm*scale)-denom_ref);
 }
 for(size_t i=budget;i<scores.size();i++)up+=std::exp(scores[i].upper-denom_ref);
 double bound=lo/(lo+up);
 if(!std::isfinite(bound))bound=0;
 if constexpr(Profile){st->screen+=ms(t);t=Clock::now();}
 if(guard&&bound<.98){Res r=attn(x,h,all);r.bound=bound;r.fallback=true;if constexpr(Profile)st->fallback+=ms(t);return r;}
 Res r;r.ids=std::move(ids);r.bound=bound;r.out.assign(x.dv,0);
 double sum=0;for(auto& z:logits){z=std::exp(z-hi);sum+=z;}
 for(size_t j=0;j<r.ids.size();j++){logits[j]/=sum;axpy(r.out.data(),x.v.data()+(size_t(g)*x.n+r.ids[j])*x.dv,float(logits[j]),x.dv);}
 r.probs=std::move(logits);if constexpr(Profile)st->values+=ms(t);return r;
}
static double rel(const std::vector<float>& a,const float* b){
 double err=0,norm=0;for(size_t i=0;i<a.size();i++){double z=double(a[i])-b[i];err+=z*z;norm+=double(b[i])*b[i];}
 return std::sqrt(err/std::max(norm,1e-20));
}
static double cos(const std::vector<float>& a,const float* b){
 double xy=0,xx=0,yy=0;for(size_t i=0;i<a.size();i++){xy+=double(a[i])*b[i];xx+=double(a[i])*a[i];yy+=double(b[i])*b[i];}
 if(xx<1e-20&&yy<1e-20)return 1;
 return xy/std::sqrt(std::max(xx*yy,1e-40));
}
static double mass(const Res& r,const float* p,int n){
 double s=0,tot=0;for(int i=0;i<n;i++)tot+=p[i];for(int i:r.ids)s+=p[i];return s/tot;
}
static Data synth(bool needle){
 Data x{0,2000,128,128,32,2,1,1/std::sqrt(128.f),{},{},{},{},{}};
 std::mt19937 gen(271828);std::normal_distribution<float> rnd(0,1);
 auto fill=[&](std::vector<float>& v,size_t n){v.resize(n);for(auto& a:v)a=rnd(gen);};
 fill(x.q,size_t(x.hq)*x.d);fill(x.k,size_t(x.hk)*x.n*x.d);fill(x.v,size_t(x.hk)*x.n*x.dv);
 if(needle){
  // Shared key in cold region, same queries within GQA group.
  for(unsigned h=0;h<x.hq;h++)for(unsigned j=0;j<x.d;j++)x.q[h*x.d+j]=1;
  for(unsigned g=0;g<x.hk;g++)for(unsigned j=0;j<x.d;j++)x.k[(g*x.n+123)*x.d+j]=3;
 }
 std::vector<int> all(x.n);std::iota(all.begin(),all.end(),0);
 for(unsigned h=0;h<x.hq;h++){auto r=attn(x,h,all);x.p.insert(x.p.end(),r.probs.begin(),r.probs.end());x.o.insert(x.o.end(),r.out.begin(),r.out.end());}
 return x;
}
static void self(){
 for(bool needle:{false,true}){
  auto x=synth(needle);Index z(x);std::vector<int> all(x.n);std::iota(all.begin(),all.end(),0);
  for(unsigned h=0;h<x.hq;h++){
   auto a=filter(x,z,h,all,false),b=filter(x,z,h,all,true);double m=mass(a,x.p.data()+h*x.n,x.n);
   require(a.bound<=m+1e-6,"bound exceeds observed mass");
   if(needle)require(!b.fallback&&m>=.98,"needle not retained");
   else require(b.fallback,"diffuse not rejected");
   require(mass(b,x.p.data()+h*x.n,x.n)>=.98,"guard lost mass");
  }
 }
 // Exact integer AVX2 dot across signs and extreme values; no saturation.
 alignas(32) int8_t b[128];alignas(32) uint8_t q[128];int sb=0,want=0;
 for(int i=0;i<128;i++){b[i]=i%2?63:-63;q[i]=i%3?127:1;sb+=b[i];want+=(int(q[i])-64)*b[i];}
 require(idot(q,b,128,sb)==want,"AVX2 integer dot mismatch");
 std::cout<<"SELF_TEST_OK: diffuse fallback / planted retention / quantization bound / AVX2 dot\n";
}
