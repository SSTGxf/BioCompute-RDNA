#pragma once
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <future>
#include <mutex>
#include <thread>
#if defined(__AVX2__) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER))
#include <immintrin.h>
#define PHOENIX_VECTOR_CHECK
#endif

namespace phoenix_host {
// One outstanding job per lane. The owner consumes its future before submitting again.
class Lane {
    std::mutex mutex;
    std::condition_variable ready;
    std::packaged_task<void()> pending;
    bool stop=false;
    std::thread worker{[this]{
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock,[this]{return stop || pending.valid();});
            if (!pending.valid()) return;
            auto job=std::move(pending);
            lock.unlock();
            job();
        }
    }};
public:
    template<class F> std::future<void> run(F f) {
        std::lock_guard<std::mutex> lock(mutex);
        if (pending.valid()) throw std::logic_error("Checkpoint lane occupied");
        pending=std::packaged_task<void()>(std::move(f));
        auto done=pending.get_future();
        ready.notify_one();
        return done;
    }
    ~Lane() {
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}
        ready.notify_one();
        worker.join();
    }
};

inline bool scalar(const char* p,size_t n) {
    if(n%4) return false;
    for(size_t i=0;i<n;i+=4){
        uint32_t bits;
        std::memcpy(&bits,p+i,4);
        if((bits&0x7f800000u)==0x7f800000u) return false;
    }
    return true;
}
#ifdef PHOENIX_VECTOR_CHECK
#ifndef __AVX2__
__attribute__((target("avx2")))
#endif
inline bool vectorCheck(const char* p,size_t n) {
    const auto mask=_mm256_set1_epi32(0x7f800000);
    while(n>=32){
        auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        auto bad=_mm256_cmpeq_epi32(_mm256_and_si256(v,mask),mask);
        if(_mm256_movemask_epi8(bad)) return false;
        p+=32;n-=32;
    }
    return scalar(p,n);
}
#endif
inline bool allFinite(const char* p,size_t n) {
#ifdef __AVX2__
    return vectorCheck(p,n);
#elif defined(PHOENIX_VECTOR_CHECK)
    if(__builtin_cpu_supports("avx2")) return vectorCheck(p,n);
#endif
    return scalar(p,n);
}
}
