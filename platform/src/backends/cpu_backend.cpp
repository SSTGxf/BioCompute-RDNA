// CPU reference backend. Provides correctness reference kernels and the
// fallback target for operations a device backend cannot execute.
#include "../internal.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace bc {
namespace detail {

namespace {

class ThreadPool {
public:
    explicit ThreadPool(int n) {
        for (int i = 0; i < n; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    int size() const { return int(workers_.size()); }

    // Runs fn(chunk) for chunk in [0, chunks) using the pool plus the caller.
    void run(int64_t chunks, const std::function<void(int64_t)>& fn) {
        std::unique_lock<std::mutex> outer(run_mutex_);  // one parallel region at a time
        {
            std::lock_guard<std::mutex> lock(m_);
            job_ = &fn;
            total_ = chunks;
            next_ = 0;
            done_ = 0;
            ++generation_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lock(m_);
        done_cv_.wait(lock, [&] { return done_ == total_; });
        job_ = nullptr;
        if (error_) {
            auto e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void work() {
        while (true) {
            int64_t i;
            const std::function<void(int64_t)>* job;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (!job_ || next_ >= total_) return;
                i = next_++;
                job = job_;
            }
            try {
                (*job)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(m_);
                if (!error_) error_ = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(m_);
            if (++done_ == total_) done_cv_.notify_all();
        }
    }
    void loop() {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [&] { return stop_ || (generation_ != seen && job_ && next_ < total_); });
                if (stop_) return;
                seen = generation_;
            }
            work();
        }
    }
    std::vector<std::thread> workers_;
    std::mutex m_, run_mutex_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int64_t)>* job_ = nullptr;
    int64_t total_ = 0, next_ = 0, done_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

int configured_threads() {
    if (const char* env = std::getenv("BIOCOMPUTE_CPU_THREADS")) {
        int n = std::atoi(env);
        if (n >= 1 && n <= 256) return n;
    }
    unsigned hw = std::thread::hardware_concurrency();
    return hw ? int(std::min(hw, 64u)) : 1;
}

ThreadPool& pool() {
    static ThreadPool p(std::max(0, configured_threads() - 1));
    return p;
}

thread_local bool in_parallel = false;

class CpuBackend final : public Backend {
public:
    explicit CpuBackend(int index) : index_(index) {
        caps_.name = "Host CPU";
        caps_.api = "host";
        caps_.driver = "biocompute-cpu-reference";
        caps_.profile = "cpu_reference";
        caps_.compute_units = uint32_t(cpu_threads());
        caps_.unified_memory = true;
        caps_.fp16_storage = true;
        caps_.fp16_compute = false;  // F16 is computed via F32 promotion
        caps_.fp64_compute = true;
        caps_.int8_compute = true;
        caps_.max_allocation_bytes = uint64_t(1) << 40;
    }
    Device device() const override { return Device(DeviceKind::CPU, index_); }
    const Capabilities& capabilities() const override { return caps_; }

    std::shared_ptr<Buffer> allocate(size_t bytes) override {
        ensure_healthy();
        if (memory_limit_) {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            BC_CHECK(stats_.bytes_in_use + bytes <= memory_limit_, OutOfMemory,
                     "allocation of " + std::to_string(bytes) + " bytes exceeds the " + device().str() +
                         " memory limit of " + std::to_string(memory_limit_) + " bytes");
        }
        auto b = std::make_shared<CpuBuffer>();
        size_t alloc = std::max<size_t>(bytes, 1);
        alloc = (alloc + 63) / 64 * 64;
#if defined(_WIN32)
        b->data = _aligned_malloc(alloc, 64);
#else
        b->data = std::aligned_alloc(64, alloc);
#endif
        BC_CHECK(b->data != nullptr, OutOfMemory, "host allocation of " + std::to_string(bytes) + " bytes failed");
        b->bytes = bytes;
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            ++stats_.allocations;
            stats_.bytes_in_use += bytes;
            stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.bytes_in_use);
        }
        std::weak_ptr<bool> alive = alive_;
        b->release = [this, alive](CpuBuffer* buf) {
#if defined(_WIN32)
            _aligned_free(buf->data);
#else
            std::free(buf->data);
#endif
            if (alive.lock()) {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                stats_.bytes_in_use -= buf->bytes;
            }
        };
        return b;
    }

    void write(Buffer& dst, size_t offset, const void* src, size_t bytes) override {
        ensure_healthy();
        auto& b = static_cast<CpuBuffer&>(dst);
        BC_CHECK(offset + bytes <= b.bytes, InvalidArgument, "host write out of bounds");
        std::memcpy(static_cast<char*>(b.data) + offset, src, bytes);
    }
    void read(const Buffer& src, size_t offset, void* dst, size_t bytes) override {
        ensure_healthy();
        auto& b = static_cast<const CpuBuffer&>(src);
        BC_CHECK(offset + bytes <= b.bytes, InvalidArgument, "host read out of bounds");
        std::memcpy(dst, static_cast<const char*>(b.data) + offset, bytes);
    }
    void copy(const Buffer& src, size_t so, Buffer& dst, size_t doff, size_t bytes) override {
        ensure_healthy();
        auto& s = static_cast<const CpuBuffer&>(src);
        auto& d = static_cast<CpuBuffer&>(dst);
        BC_CHECK(so + bytes <= s.bytes && doff + bytes <= d.bytes, InvalidArgument, "host copy out of bounds");
        std::memmove(static_cast<char*>(d.data) + doff, static_cast<const char*>(s.data) + so, bytes);
    }
    void fill(Buffer& dst, size_t offset, size_t bytes, uint32_t pattern) override {
        ensure_healthy();
        auto& d = static_cast<CpuBuffer&>(dst);
        BC_CHECK(offset + bytes <= d.bytes && offset % 4 == 0 && bytes % 4 == 0, InvalidArgument, "host fill misaligned");
        auto* p = reinterpret_cast<uint32_t*>(static_cast<char*>(d.data) + offset);
        std::fill(p, p + bytes / 4, pattern);
    }
    bool supports_dtype(DType dtype, bool compute) const override {
        if (dtype == DType::F16) return !compute;
        return true;
    }

private:
    int index_;
    Capabilities caps_;
    std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
};

}  // namespace

std::shared_ptr<Backend> create_cpu_backend(int index) { return std::make_shared<CpuBackend>(index); }

int cpu_threads() { return pool().size() + 1; }

void parallel_for(int64_t n, int64_t grain, const std::function<void(int64_t, int64_t)>& fn) {
    if (n <= 0) return;
    grain = std::max<int64_t>(grain, 1);
    int threads = cpu_threads();
    if (threads <= 1 || n <= grain || in_parallel) {
        fn(0, n);
        return;
    }
    int64_t chunks = std::min<int64_t>((n + grain - 1) / grain, int64_t(threads) * 4);
    int64_t step = (n + chunks - 1) / chunks;
    chunks = (n + step - 1) / step;
    pool().run(chunks, [&](int64_t c) {
        bool prev = in_parallel;
        in_parallel = true;
        int64_t b = c * step, e = std::min(n, b + step);
        try {
            fn(b, e);
        } catch (...) {
            in_parallel = prev;
            throw;
        }
        in_parallel = prev;
    });
}

void* cpu_ptr(const Tensor& t) {
    BC_CHECK(t.device().kind == DeviceKind::CPU, DeviceMismatch, "expected a CPU tensor");
    auto* b = static_cast<CpuBuffer*>(t.storage()->buffer.get());
    return static_cast<char*>(b->data) + t.offset() * int64_t(dtype_size(t.dtype()));
}

}  // namespace detail
}  // namespace bc
