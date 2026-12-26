// SPDX-License-Identifier: MIT
// Dense GQA tile for x86-64 AVX2 + F16C + FMA, four queries sharing a KV head.
// The caller supplies distinct, contiguous buffers. K and V hold IEEE binary16
// bits. All n visible keys must already be compacted. No implicit padding or mask.
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdint.h>
#include <immintrin.h>

namespace hkv_f16 {
static inline __m256 widen(const uint16_t* src) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
}
static inline float sum8(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
    b = _mm_add_ps(b,_mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b,_mm_shuffle_ps(b,b,1)));
}
template<int D>
static inline void scores(const float* __restrict__ q,const uint16_t* __restrict__ k,
                          std::size_t n,int d0,float scale,float* __restrict__ weights) {
    const std::size_t d = D ? D : d0;
    std::size_t i=0;
    for (;i+2<=n;i+=2) {
        // Eight independent accumulators with each converted key shared by four heads.
        __m256 a[4]={}, b[4]={};
        for (std::size_t j=0;j<d;j+=8) {
            const __m256 ka=widen(k+i*d+j), kb=widen(k+(i+1)*d+j);
            for (int h=0;h<4;++h) {
                const __m256 x=_mm256_loadu_ps(q+h*d+j);
                a[h]=_mm256_fmadd_ps(x,ka,a[h]);
                b[h]=_mm256_fmadd_ps(x,kb,b[h]);
            }
        }
        for (int h=0;h<4;++h) {
            weights[h*n+i]=sum8(a[h])*scale;
            weights[h*n+i+1]=sum8(b[h])*scale;
        }
    }
    if (i<n) {
        __m256 a[4]={};
        for (std::size_t j=0;j<d;j+=8) {
            const __m256 ka=widen(k+i*d+j);
            for (int h=0;h<4;++h)
                a[h]=_mm256_fmadd_ps(_mm256_loadu_ps(q+h*d+j),ka,a[h]);
        }
        for (int h=0;h<4;++h) weights[h*n+i]=sum8(a[h])*scale;
    }
}
static inline void softmax(float* weights,std::size_t n) {
    for (int h=0;h<4;++h) {
        float* w=weights+h*n;
        __m256 m=_mm256_set1_ps(w[0]);
        std::size_t i=0;
        for (;i+8<=n;i+=8) m=_mm256_max_ps(m,_mm256_loadu_ps(w+i));
        __m128 p=_mm_max_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps(m,1));
        p=_mm_max_ps(p,_mm_movehl_ps(p,p));
        float mx=_mm_cvtss_f32(_mm_max_ss(p,_mm_shuffle_ps(p,p,1)));
        for (;i<n;++i) mx=std::max(mx,w[i]);
        double z=0;
        for (std::size_t j=0;j<n;++j) {
            w[j]=std::exp(w[j]-mx);
            z+=w[j];
        }
        const float inv=static_cast<float>(1.0/z);
        for (std::size_t j=0;j<n;++j) w[j]*=inv;
    }
}
template<int DV>
static inline void values(const uint16_t* __restrict__ v,std::size_t n,
                          int dv0,const float* __restrict__ weights,float* __restrict__ out) {
    const std::size_t dv = DV ? DV : dv0;
    std::fill_n(out,4*dv,0.f);
    // Keep small consecutive blocks of V hot while accumulating a 4x16 output tile.
    // The order of summation follows input key order for every output component.
    constexpr std::size_t block=16;
    for (std::size_t start=0;start<n;start+=block) {
        const std::size_t end=std::min(start+block,n);
        std::size_t j=0;
        for (;j+16<=dv;j+=16) {
            __m256 a[4], b[4];
            for (int h=0;h<4;++h) {
                a[h]=_mm256_loadu_ps(out+h*dv+j);
                b[h]=_mm256_loadu_ps(out+h*dv+j+8);
            }
            for (std::size_t i=start;i<end;++i) {
                const __m256 v0=widen(v+i*dv+j), v1=widen(v+i*dv+j+8);
                for (int h=0;h<4;++h) {
                    const __m256 w=_mm256_broadcast_ss(weights+h*n+i);
                    a[h]=_mm256_fmadd_ps(v0,w,a[h]);
                    b[h]=_mm256_fmadd_ps(v1,w,b[h]);
                }
            }
            for (int h=0;h<4;++h) {
                _mm256_storeu_ps(out+h*dv+j,a[h]);
                _mm256_storeu_ps(out+h*dv+j+8,b[h]);
            }
        }
        if (j+8<=dv) {
            __m256 a[4];
            for (int h=0;h<4;++h) a[h]=_mm256_loadu_ps(out+h*dv+j);
            for (std::size_t i=start;i<end;++i) {
                const __m256 vv=widen(v+i*dv+j);
                for (int h=0;h<4;++h)
                    a[h]=_mm256_fmadd_ps(vv,_mm256_broadcast_ss(weights+h*n+i),a[h]);
            }
            for (int h=0;h<4;++h) _mm256_storeu_ps(out+h*dv+j,a[h]);
            j+=8;
        }
        for (;j<dv;++j) {
            for (std::size_t i=start;i<end;++i) {
                const float vv=_cvtsh_ss(v[i*dv+j]);
                for (int h=0;h<4;++h) out[h*dv+j]+=weights[h*n+i]*vv;
            }
        }
    }
}
} // namespace hkv_f16

// Precondition: q[4,d], k[n,d], v[n,dv], out[4,dv], scratch[4,n].
// On return scratch contains the softmax probabilities. No heap allocation.
static inline void hkv_dense4(const float *q, const uint16_t *k, const uint16_t *v,
                              int n, int d, int dv, float scale, float *out, float *scratch) {
    assert(q && k && v && out && scratch && n>0 && d>0 && d%32==0 && dv>=1 && dv<=512);
    if (d==128) hkv_f16::scores<128>(q,k,n,d,scale,scratch);
    else        hkv_f16::scores<0>(q,k,n,d,scale,scratch);
    hkv_f16::softmax(scratch,n);
    if (dv==128) hkv_f16::values<128>(v,n,dv,scratch,out);
    else         hkv_f16::values<0>(v,n,dv,scratch,out);
}
