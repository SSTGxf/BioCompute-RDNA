// Exercise the production stream with in-memory transfers, without a Vulkan SDK.
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
using U=unsigned;
using VkDeviceSize=uint64_t;
void req(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Engine {
    std::vector<std::vector<char>> buffers{{}};
    std::array<int64_t,2> deviceLocalBudget(){return {-1,0};}
    size_t allocatedBytes(){return 0;}
    size_t allocationLimitBytes(){return 1<<28;}
    size_t maxStorageBytes(){return 1<<26;}
    bool hostCached(size_t){return true;}
    size_t hostBuffer(size_t n,bool=false){buffers.emplace_back(n);return buffers.size()-1;}
    size_t tryFloats(size_t n){return hostBuffer(4*n);}
    size_t bufferBytes(size_t i){return buffers.at(i).size();}
    char* mapped(size_t i){return buffers.at(i).data();}
    void begin(){} void submit(){} void barrier(){}
    void transferBegin(U){} void transferSubmit(U){}
    bool transferPending(U){return false;}
    bool transferDone(U,bool){return true;}
    void copyRange(size_t a,size_t x,size_t b,size_t y,size_t n){
        req(x+n<=bufferBytes(a)&&y+n<=bufferBytes(b),"range");
        std::memcpy(mapped(b)+y,mapped(a)+x,n);
    }
    void transferCopy(U,size_t a,size_t x,size_t b,size_t y,size_t n){copyRange(a,x,b,y,n);}
};
#include "../src/phoenix_checkpoint.hpp"
int main(){
    namespace fs=std::filesystem;
    auto dir=fs::temp_directory_path()/("phoenix-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    req(fs::create_directory(dir),"temp");
    for(bool cache:{false,true}){
        Engine e;
        size_t n=(3<<20)+12,id=e.hostBuffer(n);
        std::vector<CheckpointStreamV3::Source> sources{{id,n}};
        CheckpointStreamV3 stream(e,1<<20,cache);
        req(stream.reserveDevice(sources,0),"reserve");
        auto p=dir/"test";
        auto side=p.string()+".fnv1a64";
        std::ofstream(p.string()+".partial")<<"stale";
        for(int i=0;i<50;++i){
            for(size_t j=0;j<n;++j)e.mapped(id)[j]=char((i+j/4096)%100);
            std::string expected="head"+std::string(e.mapped(id),n)+"end";
            stream.begin(p,sources,"head","end",i%2);
            if(i%2)std::memset(e.mapped(id),0,n);
            if(i%3)while(!stream.pump(false))std::this_thread::yield();
            else stream.finish();
            std::ifstream in(p,std::ios::binary);
            std::string got((std::istreambuf_iterator<char>(in)),{});
            in.close();
            req(got==expected,"torn snapshot");
            uint64_t digest=14695981039346656037ull,value=0;
            for(unsigned char c:got)digest=(digest^c)*1099511628211ull;
            std::ifstream(side)>>std::hex>>value;
            req(value==digest,"sidecar");
            fs::remove(p);fs::remove(side);
        }
        req(stream.timers.published==50&&stream.timers.removedPartials==1,"counts");
        for(size_t off:{size_t(4),n-4}){
            uint32_t bad=off==4?0x7fc00001:0xff800000;
            std::memcpy(e.mapped(id)+off,&bad,4);
            req(!phoenix_host::scalar(e.mapped(id),n),"scalar");
            stream.begin(p,sources,"","",false);
            bool rejected=false;
            try{stream.finish();}catch(const std::runtime_error& ex){rejected=std::string(ex.what())=="Nonfinite checkpoint snapshot";}
            req(rejected&&!fs::exists(p)&&!fs::exists(side),"nonfinite publication");
            std::memset(e.mapped(id)+off,0,4);
        }
        stream.begin(p,sources,"","",false);
        stream.pump(false);stream.abort();
        req(!fs::exists(p.string()+".partial"),"abort");
    }
    fs::remove(dir);
}
