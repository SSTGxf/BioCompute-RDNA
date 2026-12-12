#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <iomanip>
int main(int argc,char** argv){try{
    req(argc==8,"Usage: biocompute_stream transfer|scalar|vector MiB shader_dir device_index samples passes groups");
    std::string mode=argv[1];req(mode=="transfer"||mode=="scalar"||mode=="vector","Invalid mode");
    U mib=parse(argv[2],128),device=parse(argv[4],1024),reps=parse(argv[5],100),passes=parse(argv[6],16),groups=parse(argv[7],16384);
    req(mib&&reps>=3&&passes&&groups&&uint64_t(mib)*passes<=2048,"Invalid sample count, passes or size");
    VkDeviceSize bytes=VkDeviceSize(mib)*1024*1024;
    size_t count=size_t(bytes/4);
    Engine e;e.init(device,argv[3],bytes,true);
    auto a=e.floats(count),b=e.floats(count);
    e.bufferReport(a,"source");e.bufferReport(b,"destination");
    // Independent seeded nonuniform source, no compressible constant fill.
    std::mt19937 rng(42);Vec data=randomVec(count,rng);e.upload(a,data);
    bool transfer=mode=="transfer",vectorized=mode=="vector";
    U grid=e.streamGroups(bytes,vectorized,groups);
    auto emit=[&](size_t src,size_t dst){
        if(transfer)e.copy(src,dst,bytes);else e.streamCopy(src,dst,vectorized,grid);
    };
    auto stage=transfer?VK_PIPELINE_STAGE_TRANSFER_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    auto readAccess=transfer?VK_ACCESS_TRANSFER_READ_BIT:VK_ACCESS_SHADER_READ_BIT;
    auto writeAccess=transfer?VK_ACCESS_TRANSFER_WRITE_BIT:VK_ACCESS_SHADER_WRITE_BIT;
    auto check=[&](size_t id){auto got=e.download(id);req(got.size()==count&&std::memcmp(got.data(),data.data(),size_t(bytes))==0,"Copy mismatch");};
    e.begin();e.poison(b);e.barrier();emit(a,b);e.barrier();e.submit();check(b);
    std::vector<double> gpu,wall;
    for(U r=0;r<reps+2;++r){
        e.begin();e.poison(b);e.barrier();e.startTime();
        for(U j=0;j<passes;++j){
            if(j)e.barrier(stage,stage,writeAccess|readAccess,writeAccess|readAccess);
            emit(j%2?b:a,j%2?a:b);
        }
        e.endTime();e.barrier();auto t=e.submit(true);check(a);check(b);
        if(r>=2){wall.push_back(t[0]);if(t[1]>0&&std::isfinite(t[1]))gpu.push_back(t[1]);}
    }
    bool timestamp=gpu.size()==reps;
    auto samples=timestamp?gpu:wall;std::sort(samples.begin(),samples.end());
    double ms=median(samples);req(ms>0&&std::isfinite(ms),"Invalid timing");
    std::cout<<std::setprecision(9)<<"mode="<<mode<<" copy_bytes="<<bytes<<" passes="<<passes
             <<" workgroups="<<(transfer?0:grid)<<" samples="<<reps
             <<" timing_source="<<(timestamp?"gpu":"submit")
             <<" batch_median_ms="<<ms<<" batch_min_ms="<<samples.front()<<" batch_max_ms="<<samples.back()
             <<" submit_median_ms="<<median(wall)
             <<" effective_read_write_GBps="<<2.*bytes*passes/(ms*1e6)<<"\n";
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
