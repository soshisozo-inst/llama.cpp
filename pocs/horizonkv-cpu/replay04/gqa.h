// SPDX-License-Identifier: MIT
// Include after Data. Packed F32 [head,token,component] K/V. The caller provides
// count*dv floats for output and count*n floats for scratch (normalized weights).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

namespace hkv_gqa {

inline float hsum(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
    b = _mm_add_ps(b,_mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b,b,1)));
}

// Two keys in flight. Each query and key vector is shared across the tile.
// The q/k/v buffers and scratch/output must not alias.
template<int H>
inline void scaled_dot(const float* __restrict__ q, const float* __restrict__ k,
                       int n, int d, float scale, float* __restrict__ scores) {
    int i=0;
    for (;i+2<=n;i+=2) {
        __m256 a[H]={}, b[H]={};
        for (int j=0;j<d;j+=8) {
            const __m256 ka=_mm256_loadu_ps(k+i*d+j);
            const __m256 kb=_mm256_loadu_ps(k+(i+1)*d+j);
            for (int h=0;h<H;++h) {
                const __m256 x=_mm256_loadu_ps(q+h*d+j);
                a[h]=_mm256_fmadd_ps(x,ka,a[h]);
                b[h]=_mm256_fmadd_ps(x,kb,b[h]);
            }
        }
        for (int h=0;h<H;++h) {
            const float sa=hsum(a[h])*scale, sb=hsum(b[h])*scale;
            scores[h*n+i]=sa;
            scores[h*n+i+1]=sb;
        }
    }
    if (i<n) {
        __m256 a[H]={};
        for (int j=0;j<d;j+=8) {
            const __m256 ka=_mm256_loadu_ps(k+i*d+j);
            for (int h=0;h<H;++h)
                a[h]=_mm256_fmadd_ps(_mm256_loadu_ps(q+h*d+j),ka,a[h]);
        }
        for (int h=0;h<H;++h) {
            scores[h*n+i]=hsum(a[h])*scale;
        }
    }
}
template<int H>
inline void values(const float* __restrict__ v, int n, int dv, float* __restrict__ out,
                   const float* __restrict__ scores) {
    // Four keys per output update. Reuse each V load across all query heads.
    // Keeping the key tile small avoids repeatedly striding across the full V.
    std::fill_n(out,H*dv,0.0f);
    int i=0;
    for (;i+4<=n;i+=4) {
        int j=0;
        for (;j+8<=dv;j+=8) {
            const __m256 v0=_mm256_loadu_ps(v+i*dv+j);
            const __m256 v1=_mm256_loadu_ps(v+(i+1)*dv+j);
            const __m256 v2=_mm256_loadu_ps(v+(i+2)*dv+j);
            const __m256 v3=_mm256_loadu_ps(v+(i+3)*dv+j);
            for (int h=0;h<H;++h) {
                const float* w=scores+h*n+i;
                float* dst=out+h*dv+j;
                __m256 y=_mm256_loadu_ps(dst);
                y=_mm256_fmadd_ps(v0,_mm256_broadcast_ss(w),y);
                y=_mm256_fmadd_ps(v1,_mm256_broadcast_ss(w+1),y);
                y=_mm256_fmadd_ps(v2,_mm256_broadcast_ss(w+2),y);
                y=_mm256_fmadd_ps(v3,_mm256_broadcast_ss(w+3),y);
                _mm256_storeu_ps(dst,y);
            }
        }
        for (;j<dv;++j)
            for (int h=0;h<H;++h)
                for (int t=i;t<i+4;++t)
                    out[h*dv+j]+=v[t*dv+j]*scores[h*n+t];
    }
    for (;i<n;++i) {
        int j=0;
        for (;j+8<=dv;j+=8) {
            const __m256 vv=_mm256_loadu_ps(v+i*dv+j);
            for (int h=0;h<H;++h) {
                float* dst=out+h*dv+j;
                _mm256_storeu_ps(dst,_mm256_fmadd_ps(vv,_mm256_broadcast_ss(scores+h*n+i),_mm256_loadu_ps(dst)));
            }
        }
        for (;j<dv;++j)
            for (int h=0;h<H;++h) out[h*dv+j]+=v[i*dv+j]*scores[h*n+i];
    }
}
} // namespace hkv_gqa

static inline std::size_t gqa_first(const Data& x, int h0, int count) {
    const int group_size=x.hk ? int(x.hq/x.hk) : 0;
    if (group_size<=0 || x.hq%x.hk || count<1 || count>4 || h0<0 ||
        h0>int(x.hq)-count || h0/group_size!=(h0+count-1)/group_size ||
        !x.n || !x.d || x.d%8 || !x.dv)
        throw std::invalid_argument("invalid GQA tile");
    return std::size_t(h0/group_size)*x.n;
}

static inline void grouped_scores(const Data& x, int h0, int count, float* scratch) {
    const auto first=gqa_first(x,h0,count);
    const auto* q=x.q.data()+std::size_t(h0)*x.d;
    const auto* k=x.k.data()+first*x.d;
    switch (count) {
        case 4: hkv_gqa::scaled_dot<4>(q,k,x.n,x.d,x.scale,scratch); break;
        case 3: hkv_gqa::scaled_dot<3>(q,k,x.n,x.d,x.scale,scratch); break;
        case 2: hkv_gqa::scaled_dot<2>(q,k,x.n,x.d,x.scale,scratch); break;
        case 1: hkv_gqa::scaled_dot<1>(q,k,x.n,x.d,x.scale,scratch); break;
    }
}

static inline void grouped_softmax(const Data& x, int count, float* scratch) {
    const int n=int(x.n);
    if (count<1 || count>4 || n<=0) throw std::invalid_argument("invalid GQA softmax");
    for (int h=0;h<count;++h) {
        float* w=scratch+h*n;
        __m256 maxv=_mm256_set1_ps(-std::numeric_limits<float>::infinity());
        int i=0;
        for (;i+8<=n;i+=8) maxv=_mm256_max_ps(maxv,_mm256_loadu_ps(w+i));
        __m128 max4=_mm_max_ps(_mm256_castps256_ps128(maxv),_mm256_extractf128_ps(maxv,1));
        max4=_mm_max_ps(max4,_mm_movehl_ps(max4,max4));
        float mx=_mm_cvtss_f32(_mm_max_ss(max4,_mm_shuffle_ps(max4,max4,1)));
        for (;i<n;++i) mx=std::max(mx,w[i]);
        double z=0;
        for (int j=0;j<n;++j) {
            w[j]=std::exp(w[j]-mx);
            z+=w[j];
        }
        const float inv=static_cast<float>(1.0/z);
        for (int j=0;j<n;++j) w[j]*=inv;
    }
}

static inline void grouped_values(const Data& x, int h0, int count, float* out, const float* scratch) {
    const auto first=gqa_first(x,h0,count);
    const auto* v=x.v.data()+first*x.dv;
    switch (count) {
        case 4: hkv_gqa::values<4>(v,x.n,x.dv,out,scratch); break;
        case 3: hkv_gqa::values<3>(v,x.n,x.dv,out,scratch); break;
        case 2: hkv_gqa::values<2>(v,x.n,x.dv,out,scratch); break;
        case 1: hkv_gqa::values<1>(v,x.n,x.dv,out,scratch); break;
    }
}

static inline void grouped(const Data& x, int h0, int count, float* out, float* scratch) {
    grouped_scores(x,h0,count,scratch);
    grouped_softmax(x,count,scratch);
    grouped_values(x,h0,count,out,scratch);
}
