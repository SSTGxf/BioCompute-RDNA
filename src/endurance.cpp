#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <iomanip>
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}
static int64_t utcMs(){return std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();}
int main(int argc,char** argv){try{
    req(argc==11,"Usage: biocompute_endurance fp32|packed|native M N K shader_dir device_index variant seconds warmup_seconds batch");
    std::string mode=argv[1];
    req(mode=="fp32"||mode=="packed"||mode=="native","Invalid precision");
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024),device=parse(argv[6],1024);
    U variant=parse(argv[7],42),duration=parse(argv[8],300),warmup=parse(argv[9],120),batch=parse(argv[10],16);
    req(m&&n&&k&&duration&&batch,"Invalid dimensions or duration");
    bool native=mode=="native",packed=mode!="fp32";
    U flags=packed?1u:0u;
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,argv[5],4*std::max({ac,bc,cc,size_t(n)}),true);
    if(native&&!e.hasNativeHalf()){std::cout<<"SKIP: native FP16 unavailable\n";return 77;}
    U precision=mode=="fp32"?0u:mode=="packed"?1u:2u;
    bool apex=variant>=7;
    req(!apex||((n%(packed?8:4)==0)&&(k%(packed?8:4)==0)),"Apex requires aligned strides");
    req(apex?e.loadApex(argv[5],variant-7,precision):e.hasVariant(variant,native),"Requested kernel unavailable");
    req(variant!=6||(!packed&&n%4==0&&k%4==0),"Vector GEMM requires aligned FP32");
    std::mt19937 rng(42);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias=randomVec(n,rng);
    if(packed)for(auto* v:{&av,&bv})for(auto& x:*v)x=std::round(x*(native?16:1024))/(native?16:1024);
    auto a=e.floats(ac),b=e.floats(bc),c=e.floats(cc),d=e.floats(n);
    e.upload(a,av);e.upload(b,bv);e.upload(d,bias);
    if(packed){
        auto pa=e.floats((ac+1)/2),pb=e.floats((bc+1)/2);
        e.begin();e.pack(a,pa,U(ac));e.pack(b,pb,U(bc));e.barrier();e.submit();a=pa;b=pb;
    }
    const auto ref=cpuGemm(av,bv,bias,m,n,k,flags);
    auto dispatch=[&](U count){
        e.begin();e.poison(c);e.barrier();e.startTime();
        for(U j=0;j<count;++j){
            if(j)e.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_WRITE_BIT);
            if(apex)e.apexGemm(a,b,c,d,m,n,k,flags,variant-7,precision);
            else e.gemm(a,b,c,d,m,n,k,flags,native,variant);
        }
        e.endTime();e.barrier();return e.submit(true);
    };
    auto check=[&](){compare(e.download(c),ref,.002,.0002,"endurance_reference");};
    dispatch(1);check();
    std::cout<<"endurance_config=1 precision="<<mode<<" M="<<m<<" N="<<n<<" K="<<k
             <<" variant="<<variant<<" batch="<<batch<<" warmup_seconds="<<warmup
             <<" requested_seconds="<<duration<<std::endl;
    auto w=Clock::now();while(seconds(w,Clock::now())<warmup)dispatch(batch);
    if(warmup)check();
    auto begin=Clock::now(),window=begin;
    auto startUtc=utcMs(),windowUtc=startUtc;
    uint64_t total=0,win=0,validGpu=0,winValidGpu=0;double gpuMs=0,winGpuMs=0;
    const double gflop=2.*m*n*k/1e9;
    std::cout<<std::setprecision(12)<<"measurement_start_ms="<<startUtc<<std::endl;
    while(seconds(begin,Clock::now())<duration){
        auto t=dispatch(batch);total+=batch;win+=batch;
        if(t[1]>0&&std::isfinite(t[1])){gpuMs+=t[1];winGpuMs+=t[1];validGpu+=batch;winValidGpu+=batch;}
        auto now=Clock::now();
        if(seconds(window,now)>=1.0||seconds(begin,now)>=duration){
            // Verify final output of each approximately one-second batch window.
            // Readback overhead is included in wall throughput, excluded from GPU time.
            check();now=Clock::now();auto endUtc=utcMs();
            double wall=seconds(window,now);
            std::cout<<"window_start_ms="<<windowUtc<<" window_end_ms="<<endUtc
                     <<" dispatches="<<win<<" wall_seconds="<<wall
                     <<" wall_GFLOPS="<<win*gflop/wall;
            if(winValidGpu==win&&winGpuMs>0)std::cout<<" gpu_GFLOPS="<<win*gflop*1000/winGpuMs
                                                   <<" gpu_busy_fraction="<<winGpuMs/(wall*1000);
            std::cout<<std::endl;
            window=now;windowUtc=endUtc;win=winValidGpu=0;winGpuMs=0;
        }
    }
    // A deadline can be crossed between iterations; account for any last partial window.
    if(win){
        check();auto now=Clock::now();auto endUtc=utcMs();double wall=seconds(window,now);
        std::cout<<"window_start_ms="<<windowUtc<<" window_end_ms="<<endUtc<<" dispatches="<<win
                 <<" wall_seconds="<<wall<<" wall_GFLOPS="<<win*gflop/wall;
        if(winValidGpu==win&&winGpuMs>0)std::cout<<" gpu_GFLOPS="<<win*gflop*1000/winGpuMs
                                               <<" gpu_busy_fraction="<<winGpuMs/(wall*1000);
        std::cout<<std::endl;
    }
    double wall=seconds(begin,Clock::now());
    std::cout<<"measurement_end_ms="<<utcMs()<<" total_dispatches="<<total
             <<" measured_seconds="<<wall<<" wall_GFLOPS="<<total*gflop/wall;
    if(validGpu==total&&gpuMs>0)std::cout<<" gpu_GFLOPS="<<total*gflop*1000/gpuMs
                                      <<" gpu_busy_fraction="<<gpuMs/(wall*1000);
    std::cout<<std::endl;e.memoryReport();std::cout<<"PASS"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
