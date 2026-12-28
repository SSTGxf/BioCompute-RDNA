// Common buffer bookkeeping for backends: handle table over the MemoryPool.
#pragma once
#include "memory.hpp"
#include <unordered_map>

namespace bc {

class PooledBackend : public ComputeBackend {
public:
    BufferHandle create_buffer(uint64_t bytes, const std::string& tag) override {
        if (!bytes) bytes = 4;
        RawBlock b = pool_->acquire(bytes, tag);
        BufferHandle h{next_++};
        buffers_[h.id] = Entry{b, bytes, tag, generation_};
        return h;
    }
    void release(BufferHandle h) override {
        auto it = buffers_.find(h.id);
        if (it == buffers_.end()) return;
        if (it->second.generation == generation_) pool_->release(it->second.block, it->second.tag);
        buffers_.erase(it);
    }
    uint64_t buffer_size(BufferHandle h) const override { return entry(h).bytes; }
    MemoryStats memory_stats() const override {
        MemoryStats s = pool_->stats();
        os_memory(s.os_budget, s.os_usage);
        return s;
    }
    void set_memory_budget(uint64_t bytes) override { pool_->set_budget(bytes); }
    void trim_memory() override { pool_->trim(); }

protected:
    struct Entry {
        RawBlock block;
        uint64_t bytes = 0;
        std::string tag;
        uint32_t generation = 0;
    };
    void init_pool(MemoryPool::Alloc a, MemoryPool::Free f, uint64_t budget) {
        pool_ = std::make_unique<MemoryPool>(std::move(a), std::move(f), budget);
    }
    void release_all() {
        for (auto& [id, e] : buffers_)
            if (e.generation == generation_) pool_->release(e.block, e.tag);
        buffers_.clear();
    }
    // Device lost: raw blocks are gone with the device; invalidate every handle.
    void invalidate_all() {
        pool_->forget_all();
        ++generation_;
    }
    const Entry& entry(BufferHandle h) const {
        auto it = buffers_.find(h.id);
        if (it == buffers_.end()) throw std::runtime_error("invalid buffer handle " + std::to_string(h.id));
        if (it->second.generation != generation_) throw DeviceLost("buffer " + std::to_string(h.id) + " belonged to a lost device");
        return it->second;
    }
    void* raw(BufferHandle h) const { return entry(h).block.raw; }
    virtual void os_memory(uint64_t& budget, uint64_t& usage) const { budget = usage = 0; }
    std::unique_ptr<MemoryPool> pool_;
    std::unordered_map<uint32_t, Entry> buffers_;
    uint32_t next_ = 1, generation_ = 0;
};

}  // namespace bc
