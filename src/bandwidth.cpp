#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <iomanip>
int main(int argc,char** argv){try{
    req(argc==5,"Usage: biocompute_bandwidth MiB shader_dir device_index repeats");
    U mib=parse(argv[1],128),device=parse(argv[3],1024),reps=parse(argv[4],100);
    req(mib&&reps>=3,"MiB 1..128 and repeats 3..100 required");
    const VkDeviceSize bytes=VkDeviceSize(mib)*1024*1024;
    size_t count=size_t(bytes/4);
    Engine e;e.init(device,argv[2],bytes);
    auto src=e.floats(count),dst=e.floats(count);
    std::mt19937 rng(42);Vec data=randomVec(count,rng);
    e.upload(src,data);
    std::vector<double> gpu,wall;
    for(U r=0;r<reps+2;++r){
        e.begin();e.poison(dst);e.barrier();e.startTime();
        e.copy(src,dst,bytes);e.endTime();e.barrier();auto t=e.submit(true);
        auto read=e.download(dst);
        req(read.size()==data.size()&&std::memcmp(read.data(),data.data(),size_t(bytes))==0,"Copy validation failed");
        if(r>=2){wall.push_back(t[0]);if(t[1]>0&&std::isfinite(t[1]))gpu.push_back(t[1]);}
    }
    bool timestamp=gpu.size()==reps;
    auto samples=timestamp?gpu:wall;
    std::sort(samples.begin(),samples.end());
    double ms=median(samples);req(ms>0&&std::isfinite(ms),"Invalid timing");
    std::cout<<std::setprecision(9)<<"copy_bytes="<<bytes<<" repeats="<<reps
             <<" timing_source="<<(timestamp?"gpu":"submit")
             <<" median_ms="<<ms<<" min_ms="<<samples.front()<<" max_ms="<<samples.back()
             <<" submit_median_ms="<<median(wall)
             <<" effective_read_write_GBps="<<2.*bytes/(ms*1e6)<<"\n";
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
