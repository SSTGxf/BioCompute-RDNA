// Apex Tech V4.2.1 Checkpoint Engine V3.1: bounded, chunked, double-buffered checkpoint streaming.
//
// Replaces the V4.1 asynchronous snapshot (one host copy of every weight and moment, capped
// at 1 GiB) with a stream that never holds more than two staging chunks plus one CPU copy.
//
// Consistency (no torn snapshots):
//  * device mode: begin() records VRAM->VRAM copies of every tensor into dedicated snapshot
//    buffers in ONE queue submission that executes after all previously submitted training
//    work. Training then continues; the stream reads only the immutable snapshot.
//  * host mode (snapshot VRAM unavailable or refused): begin() streams directly from the live
//    tensors and finish() is called immediately, so no training step can run in between.
// Ordering: chunk i is always handed to the writer before chunk i+1; a staging slot is only
// refilled after the writer has released it.
// Integrity: the file layout and the FNV-1a 64 sidecar are identical to V1/V2 checkpoints,
// computed incrementally over the same byte sequence. Publication is atomic: data goes to
// <path>.partial, is flushed and synced, then renamed; the sidecar is published the same way.
#pragma once
#include <cstdio>
#include "phoenix_host.hpp"
#include <future>
#include <memory>
#include <thread>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

struct CheckpointTimers{double copy=0,hash=0,validate=0,sync=0,transfer=0,serialize=0,checksum=0,blocking=0,snapshot=0;uint64_t chunks=0,bytes=0,deviceSnapshots=0,hostStreams=0,published=0,removedPartials=0,retentionDeleted=0;};

class CheckpointStreamV3{
public:
    struct Source{size_t id;VkDeviceSize bytes;};
    static uint64_t fnv(uint64_t h,const void* data,size_t n){auto p=static_cast<const unsigned char*>(data);for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}

    explicit CheckpointStreamV3(Engine& engine,VkDeviceSize chunkBytes,bool cache=true):cached(cache),e(engine),chunk(std::max<VkDeviceSize>(1<<20,chunkBytes/4*4)){}
    ~CheckpointStreamV3(){try{if(active||file)abort();}catch(...){}}
    bool busy()const{return active;}
    bool deviceMode()const{return useDevice;}
    CheckpointTimers timers;

    // Ensures snapshot buffers exist for `sources` (returns false when VRAM is not available).
    bool reserveDevice(const std::vector<Source>& sources,VkDeviceSize headroom){
        if(!snap.empty())return true;
        VkDeviceSize total=0;for(auto& s:sources)total+=s.bytes;
        auto budget=e.deviceLocalBudget();
        if(e.allocatedBytes()+total>e.allocationLimitBytes()){std::cout<<"checkpoint_v3_device_snapshot=refused reason=allocation_budget\n";return false;}
        if(budget[0]>=0&&budget[1]+int64_t(total+headroom)>budget[0]){std::cout<<"checkpoint_v3_device_snapshot=refused reason=driver_budget\n";return false;}
        // Snapshot buffers of at most 256 MiB (and the device's storage-buffer range), filled
        // with whole tensors in order.
        const VkDeviceSize cap=std::min<VkDeviceSize>(VkDeviceSize(256)<<20,e.maxStorageBytes()/4*4);VkDeviceSize used=0;std::vector<VkDeviceSize> sizes;
        for(auto& s:sources){if(s.bytes>cap){std::cout<<"checkpoint_v3_device_snapshot=refused reason=tensor_exceeds_buffer_range\n";return false;}if(used&&used+s.bytes>cap){sizes.push_back(used);used=0;}used+=s.bytes;}
        if(used)sizes.push_back(used);
        for(auto bytes:sizes){size_t id=e.tryFloats(size_t(bytes/4));if(id==SIZE_MAX){std::cout<<"checkpoint_v3_device_snapshot=refused reason=allocation_failed\n";snap.clear();return false;}snap.push_back(id);}
        std::cout<<"checkpoint_v3_device_snapshot=reserved bytes="<<total<<" buffers="<<snap.size()<<"\n";return true;
    }

    // Starts a checkpoint. prefix = header bytes (+ data key), suffix = trailer bytes.
    void begin(const std::filesystem::path& target,const std::vector<Source>& sources,std::string prefix,std::string suffix,bool device){
        req(!active,"Checkpoint stream already active");
        auto t0=std::chrono::steady_clock::now();
        path=target;temp=target;temp+=".partial";
        req(!std::filesystem::exists(path),"Checkpoint exists");
        if(std::filesystem::exists(temp)){ // Interrupted earlier write: never a valid checkpoint (publication is atomic).
            std::error_code ec;std::filesystem::remove(temp,ec);req(!ec,"Stale partial checkpoint could not be removed");
            ++timers.removedPartials;std::cout<<"checkpoint_v3_stale_partial_removed="<<temp.string()<<"\n";}
        if(cached&&!host){try{host.reset(new char[size_t(chunk)]);}catch(const std::bad_alloc&){cached=false;}}
        if(!staging[0]){staging[0]=e.hostBuffer(chunk,cached);staging[1]=e.hostBuffer(chunk,cached);}
        tail=std::move(suffix);useDevice=device&&!snap.empty();
        // Logical payload = concatenation of sources; plan the reads as (buffer, offset, bytes).
        plan.clear();total=0;
        if(useDevice){
            // One submission copies every tensor into the snapshot buffers.
            auto ts=std::chrono::steady_clock::now();
            e.begin();e.barrier();size_t buffer=0;VkDeviceSize off=0;
            for(auto& s:sources){
                if(off+s.bytes>e.bufferBytes(snap[buffer])){req(off==e.bufferBytes(snap[buffer]),"Snapshot layout");++buffer;off=0;}
                req(buffer<snap.size(),"Snapshot capacity");e.copyRange(s.id,0,snap[buffer],off,s.bytes);off+=s.bytes;
            }
            e.barrier();e.submit();
            timers.snapshot+=std::chrono::duration<double>(std::chrono::steady_clock::now()-ts).count();
            for(size_t id:snap)addPlan(id,0,e.bufferBytes(id));
            ++timers.deviceSnapshots;
        }else{for(auto& s:sources)addPlan(s.id,0,s.bytes);++timers.hostStreams;}
        file=std::fopen(temp.string().c_str(),"wb");req(file!=nullptr,"Checkpoint open");
        std::setvbuf(file,nullptr,_IOFBF,1<<20);
        digest=14695981039346656037ull;finite=true;written=0;
        writeChunk(prefix.data(),prefix.size(),false);
        next=0;handed=0;slots[0]=slots[1]=Slot{};active=true;
        timers.blocking+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        std::cout<<"checkpoint_v3_begin="<<path.string()<<" mode="<<(useDevice?"device_snapshot":"host_stream")<<" payload_bytes="<<total<<" staging_cached="<<e.hostCached(staging[0])<<" cached="<<cached<<" chunk_bytes="<<chunk<<"\n";
    }

    // Advances the stream. Non-blocking unless `wait`; returns true when published.
    // Overlap: while the writer thread serializes chunk i from one staging slot, the GPU
    // fills the other slot with chunk i+1.
    bool pump(bool wait){
        if(!active)return true;
        auto t0=std::chrono::steady_clock::now();
        bool publishedNow=false;
        for(;;){
            bool progress=false;
            for(U s=0;s<2;++s)if(slots[s].state==Slot::Gpu){
                auto tt=std::chrono::steady_clock::now();
                bool done=e.transferDone(s,wait&&slots[s].chunk==handed);
                timers.transfer+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tt).count();
                if(done){slots[s].state=Slot::Ready;progress=true;}
            }
            if(writer.valid() && copied.exchange(false)){
                slots[writerSlot].state=Slot::Free;
                writerSlot=2;
                progress=true;
            }
            if(writer.valid()&&(wait||writer.wait_for(std::chrono::seconds(0))==std::future_status::ready)){finishWriter();progress=true;}
            if(!writer.valid())for(U s=0;s<2;++s)if(slots[s].state==Slot::Ready&&slots[s].chunk==handed){
                slots[s].state=Slot::Writing;writerSlot=s;++handed;progress=true;
                const char* data=static_cast<const char*>(e.mapped(staging[s]));size_t n=size_t(slots[s].bytes);
                copied=false;
                writer=ioLane.run([this,data,n]{
                    if(cached){
                        auto start=std::chrono::steady_clock::now();
                        std::memcpy(host.get(),data,n);
                        copied=true; // GPU may refill this slot while CPU consumers run.
                        timers.copy+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                    }
                    writeChunk(cached?host.get():data,n,true);
                });break;
            }
            for(U s=0;s<2;++s)if(slots[s].state==Slot::Free&&next<plan.size()){
                auto& r=plan[next];e.transferBegin(s);VkDeviceSize dst=0;for(auto& g:r.regions){e.transferCopy(s,g.id,g.offset,staging[s],dst,g.bytes);dst+=g.bytes;}e.transferSubmit(s);
                slots[s].state=Slot::Gpu;slots[s].chunk=next;slots[s].bytes=r.bytes;++next;++timers.chunks;progress=true;
            }
            if(next==plan.size()&&handed==plan.size()&&!writer.valid()){publish();publishedNow=true;break;}
            if(!progress&&!wait)break;
        }
        timers.blocking+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        return publishedNow;
    }
    void finish(){if(active)pump(true);}
    void abort(){
        for(U s=0;s<2;++s)if(e.transferPending(s))e.transferDone(s,true);
        if(writer.valid())writer.wait();
        if(file){std::fclose(file);file=nullptr;}
        std::error_code ec;std::filesystem::remove(temp,ec);active=false;
    }
    // Keeps the newest `keep` periodic checkpoints named <base>.step<N> (0 keeps all).
    void retain(const std::filesystem::path& base,U keep){
        if(!keep)return;auto dir=base.has_parent_path()?base.parent_path():std::filesystem::path(".");
        std::string prefix=base.filename().string()+".step";std::vector<std::pair<uint64_t,std::filesystem::path>> found;
        for(auto& entry:std::filesystem::directory_iterator(dir)){auto name=entry.path().filename().string();
            if(name.rfind(prefix,0)!=0)continue;auto rest=name.substr(prefix.size());
            if(rest.empty()||rest.find_first_not_of("0123456789")!=std::string::npos)continue;found.push_back({std::stoull(rest),entry.path()});}
        std::sort(found.begin(),found.end());
        for(size_t i=0;i+keep<found.size();++i){std::error_code ec;std::filesystem::remove(found[i].second,ec);auto side=found[i].second;side+=".fnv1a64";std::filesystem::remove(side,ec);++timers.retentionDeleted;std::cout<<"checkpoint_v3_retention_removed="<<found[i].second.string()<<"\n";}
    }
private:
    struct Slot{enum State{Free,Gpu,Ready,Writing} state=Free;size_t chunk=0;VkDeviceSize bytes=0;};
    struct Region{size_t id;VkDeviceSize offset,bytes;};
    struct Read{std::vector<Region> regions;VkDeviceSize bytes=0;};
    bool cached;
    std::unique_ptr<char[]> host;
    std::atomic<bool> copied{false};
    Engine& e;VkDeviceSize chunk;std::vector<size_t> snap;size_t staging[2]{0,0};
    std::vector<Read> plan;VkDeviceSize total=0;size_t next=0,handed=0;Slot slots[2];U writerSlot=0;
    std::future<void> writer;std::FILE* file=nullptr;uint64_t digest=0;bool finite=true,active=false,useDevice=false;uint64_t written=0;
    std::filesystem::path path,temp;std::string tail;
    phoenix_host::Lane checkLane,ioLane;
    // Packs consecutive tensor ranges into chunk-sized reads (small tensors share one transfer).
    void addPlan(size_t id,VkDeviceSize offset,VkDeviceSize bytes){
        total+=bytes;VkDeviceSize o=0;
        while(o<bytes){if(plan.empty()||plan.back().bytes==chunk)plan.push_back(Read{});auto& r=plan.back();
            VkDeviceSize n=std::min(chunk-r.bytes,bytes-o);r.regions.push_back({id,offset+o,n});r.bytes+=n;o+=n;}
    }
    void finishWriter(){auto w=std::move(writer);if(writerSlot<2)slots[writerSlot].state=Slot::Free;w.get();}
    // Runs on the writer thread for payload chunks (strictly in order) and on the caller thread
    // for the header and trailer. The finite check covers payload floats only.
    // Payload chunks: the sequential FNV digest and finite check run on a helper thread while
    // this thread writes the same bytes, and both finish before the chunk's slot is released.
    void writeChunk(const char* data,size_t n,bool payload){
        using Clock=std::chrono::steady_clock;
        auto check=[this,data,n,payload]{
            auto start=Clock::now();
            digest=fnv(digest,data,n);
            auto hashed=Clock::now();
            if(payload && !phoenix_host::allFinite(data,n))finite=false;
            auto end=Clock::now();
            timers.hash+=std::chrono::duration<double>(hashed-start).count();
            timers.validate+=std::chrono::duration<double>(end-hashed).count();
            timers.checksum+=std::chrono::duration<double>(end-start).count();
        };
        std::future<void> sum;
        if(payload)sum=checkLane.run(check);
        else check();
        auto c1=std::chrono::steady_clock::now();
        size_t put=std::fwrite(data,1,n,file);
        timers.serialize+=std::chrono::duration<double>(std::chrono::steady_clock::now()-c1).count();
        if(sum.valid())sum.get();
        req(put==n,"Checkpoint write");written+=n;timers.bytes+=n;
    }
    void publish(){
        if(!tail.empty())writeChunk(tail.data(),tail.size(),false);
        auto syncStart=std::chrono::steady_clock::now();
        bool ok=std::fflush(file)==0;
#ifdef _WIN32
        ok=ok&&_commit(_fileno(file))==0;
#else
        ok=ok&&fsync(fileno(file))==0;
#endif
        ok=std::fclose(file)==0&&ok;file=nullptr;active=false;
        if(!ok||!finite){std::error_code ec;std::filesystem::remove(temp,ec);req(ok,"Checkpoint flush/close");req(finite,"Nonfinite checkpoint snapshot");}
        req(!std::filesystem::exists(path),"Checkpoint target occupied");
        std::filesystem::rename(temp,path);
        auto side=path;side+=".fnv1a64";auto sideTemp=side;sideTemp+=".partial";
        {std::ofstream o(sideTemp,std::ios::trunc);o<<std::hex<<digest<<"\n";o.close();req(bool(o),"Checkpoint checksum write failed");}
        std::error_code ec;std::filesystem::remove(side,ec);std::filesystem::rename(sideTemp,side);
        timers.sync+=std::chrono::duration<double>(std::chrono::steady_clock::now()-syncStart).count();
        ++timers.published;
        std::cout<<"checkpoint_v3_published="<<path.string()<<" bytes="<<written<<"\n";
    }
};
