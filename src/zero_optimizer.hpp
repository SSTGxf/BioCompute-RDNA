#pragma once
#include "phoenix_host.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <memory>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define ZERO_AVX __declspec(noinline)
#else
#define ZERO_AVX __attribute__((target("avx"),noinline))
#endif
#endif
namespace zero {
inline bool avx(){
#if defined(_M_X64)
    int r[4]; __cpuid(r,1);
    return (r[2]&0x18000000)==0x18000000 && (_xgetbv(0)&6)==6;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("avx");
#else
    return false;
#endif
}
struct Step {
    float rate,keep,scale,b1,b2;
    Step(float lr,float decay,float coef,unsigned step):
        rate(lr),keep(1-lr*decay),scale(coef),b1(1-std::pow(.9f,float(step))),b2(1-std::pow(.95f,float(step))){
        if(!step||!std::isfinite(coef)||coef<=0)throw std::invalid_argument("Invalid AdamW controls");
    }
    void scalar(float* w,const float* g,float* m,float* v,size_t n)const{
        for(size_t i=0;i<n;++i){
            float x=g[i]*scale;
            m[i]=.9f*m[i]+.1f*x;
            v[i]=.95f*v[i]+.05f*x*x;
            w[i]=w[i]*keep-rate*(m[i]/b1)/(std::sqrt(v[i]/b2)+1e-8f);
        }
    }
#ifdef ZERO_AVX
    ZERO_AVX void vector8(float* w,const float* g,float* m,float* v,size_t n)const{
        size_t i=0;
        for(;i+8<=n;i+=8){
            auto x=_mm256_mul_ps(_mm256_loadu_ps(g+i),_mm256_set1_ps(scale));
            auto a=_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(.9f),_mm256_loadu_ps(m+i)),
                                 _mm256_mul_ps(_mm256_set1_ps(.1f),x));
            auto b=_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(.95f),_mm256_loadu_ps(v+i)),
                                 _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(.05f),x),x));
            _mm256_storeu_ps(m+i,a);
            _mm256_storeu_ps(v+i,b);
            auto denom=_mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(b,_mm256_set1_ps(b2))),_mm256_set1_ps(1e-8f));
            auto delta=_mm256_div_ps(_mm256_mul_ps(_mm256_set1_ps(rate),_mm256_div_ps(a,_mm256_set1_ps(b1))),denom);
            _mm256_storeu_ps(w+i,_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w+i),_mm256_set1_ps(keep)),delta));
        }
        scalar(w+i,g+i,m+i,v+i,n-i);
    }
#endif
};
class Optimizer {
    std::vector<std::unique_ptr<phoenix_host::Lane>> lanes;
    bool simd;
public:
    explicit Optimizer(unsigned threads,bool allowVector=true):simd(allowVector&&avx()){
        if(!threads||threads>64)throw std::invalid_argument("zero_threads must be 1..64");
        while(--threads)lanes.emplace_back(new phoenix_host::Lane);
    }
    const char* backend()const{return simd?"avx":"scalar";}
    void update(std::vector<float>& w,const std::vector<float>& g,std::vector<float>& state,Step step){
        const size_t n=w.size();
        if(!n||g.size()!=n||state.size()!=2*n)throw std::invalid_argument("AdamW shape");
        size_t parts=std::min(lanes.size()+1,1+(n-1)/65536);
        auto part=[&](size_t j){
            size_t i=n*j/parts,count=n*(j+1)/parts-i;
            auto m=state.data()+i,v=m+n;
#ifdef ZERO_AVX
            if(simd)return step.vector8(w.data()+i,g.data()+i,m,v,count);
#endif
            step.scalar(w.data()+i,g.data()+i,m,v,count);
        };
        std::vector<std::future<void>> jobs;
        jobs.reserve(parts-1);
        try{
            for(size_t j=1;j<parts;++j)jobs.push_back(lanes[j-1]->run([&,j]{part(j);}));
            part(0);
            for(auto& job:jobs)job.get();
        }catch(...){
            for(auto& job:jobs)if(job.valid())job.wait();
            throw;
        }
        if(!phoenix_host::allFinite(reinterpret_cast<const char*>(w.data()),4*n)||
           !phoenix_host::allFinite(reinterpret_cast<const char*>(state.data()),8*n))
            throw std::runtime_error("Nonfinite CPU optimizer output; aborting step");
    }
};
}
