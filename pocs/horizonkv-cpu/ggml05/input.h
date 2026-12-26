// SPDX-License-Identifier: MIT
#pragma once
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
