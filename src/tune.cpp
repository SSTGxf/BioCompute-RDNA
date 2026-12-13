#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <iomanip>
struct Sample { U variant; std::vector<double> gpu,wall; };
static double pct(std::vector<double> x,double p){
    std::sort(x.begin(),x.end());double i=p*(x.size()-1);
    size_t lo=size_t(i),hi=std::min(lo+1,x.size()-1);return x[lo]+(x[hi]-x[lo])*(i-lo);
}
int main(int argc,char** argv){try{
    req(argc>=9&&argc<=12,"Usage: biocompute_tune fp32|packed|native M N K shader_dir device_index baseline|tile16|tile32|tile64|depth8|depth32|vector16|auto repeats [plain|bias|relu] [batch_dispatches] [subgroup_0_32_64]");
    std::string mode=argv[1],selection=argv[7],epilogue=argc>=10?argv[9]:"plain";
    req(mode=="fp32"||mode=="packed"||mode=="native","Invalid precision");
    req(selection=="baseline"||selection=="tile16"||selection=="tile32"||selection=="tile64"||selection=="depth8"||selection=="depth32"||selection=="vector16"||selection=="auto","Invalid selection");
    req(epilogue=="plain"||epilogue=="bias"||epilogue=="relu","Invalid epilogue");
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024),device=parse(argv[6],1024),reps=parse(argv[8],100);
    req(m&&n&&k&&reps>=3,"Positive shape and 3..100 samples required");
    U batch=argc>=11?parse(argv[10],16):1, subgroup=argc>=12?parse(argv[11],64):0;
    req(batch>=1&&(subgroup==0||subgroup==32||subgroup==64),"Invalid batch or subgroup");
    bool native=mode=="native",packed=mode!="fp32";
    U flags=(packed?1u:0u)|(epilogue=="bias"?2u:epilogue=="relu"?6u:0u);
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,argv[5],4*std::max({ac,bc,cc,size_t(n)}),true,subgroup);
    if(native&&!e.hasNativeHalf()){std::cout<<"SKIP: native FP16 unavailable\n";return 77;}
    std::mt19937 rng(42);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias=randomVec(n,rng);
    // The same exact binary16 inputs/products as the original native benchmark.
    if(packed)for(auto* v:{&av,&bv})for(auto& x:*v)x=std::round(x*(native?16:1024))/(native?16:1024);
    auto a=e.floats(ac),b=e.floats(bc),c=e.floats(cc),d=e.floats(n);
    e.upload(a,av);e.upload(b,bv);e.upload(d,bias);
    if(packed){
        auto pa=e.floats((ac+1)/2),pb=e.floats((bc+1)/2);
        e.begin();e.pack(a,pa,U(ac));e.pack(b,pb,U(bc));e.barrier();e.submit();
        a=pa;b=pb;
    }
    const auto ref=cpuGemm(av,bv,bias,m,n,k,flags);
    std::vector<Sample> candidates;
    const char* names[]={"baseline","tile16","tile32","tile64","depth8","depth32","vector16"};
    for(U v=0;v<7;++v){
        if(selection!="auto"&&selection!=names[v])continue;
        if(!e.hasVariant(v,native)||(v==6&&(packed||n%4||k%4))){std::cout<<"candidate_unavailable="<<v<<"\n";continue;}
        candidates.push_back({v,{},{}});
    }
    req(!candidates.empty(),"No supported candidates");
    // Standalone correctness pass prevents a later dispatch in a batch from
    // masking a candidate that fails to fully write its first output.
    for(auto& s:candidates){
        e.begin();e.poison(c);e.barrier();e.gemm(a,b,c,d,m,n,k,flags,native,s.variant);e.barrier();e.submit();
        compare(e.download(c),ref,.002,.0002,"single_dispatch");
    }
    // Interleave candidates, rotate ordering every round; identical inputs.
    // Readback + numerical validation is outside the timestamp/submit interval.
    for(U r=0;r<reps+2;++r){
        for(size_t i=0;i<candidates.size();++i){
            auto& sample=candidates[(i+r)%candidates.size()];
            e.begin();e.poison(c);e.barrier();e.startTime();
            for(U j=0;j<batch;++j){
                if(j)e.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_WRITE_BIT);
                e.gemm(a,b,c,d,m,n,k,flags,native,sample.variant);
            }
            e.endTime();e.barrier();auto t=e.submit(true);
            compare(e.download(c),ref,.002,.0002,"tuned_gemm");
            if(r>=2){sample.wall.push_back(t[0]/batch);if(t[1]>0&&std::isfinite(t[1]))sample.gpu.push_back(t[1]/batch);}
        }
    }
    bool gpu=std::all_of(candidates.begin(),candidates.end(),[&](auto& s){return s.gpu.size()==reps;});
    std::cout<<std::setprecision(9)<<"shape="<<m<<"x"<<n<<"x"<<k<<" precision="<<mode
             <<" epilogue="<<epilogue<<" dispatches_per_sample="<<batch<<" requested_subgroup="<<subgroup<<" measured_repeats="<<reps<<" timing_source="<<(gpu?"gpu":"submit")<<"\n";
    double best=std::numeric_limits<double>::infinity(),baseTime=0;U winner=0;
    for(auto& s:candidates){
        const auto& t=gpu?s.gpu:s.wall;
        double ms=median(t);req(ms>0&&std::isfinite(ms),"Invalid timing");
        if(s.variant==0)baseTime=ms;
        if(ms<best){best=ms;winner=s.variant;}
        std::cout<<"candidate="<<s.variant<<" median_ms="<<ms<<" p10_ms="<<pct(t,.1)
                 <<" p90_ms="<<pct(t,.9)<<" submit_median_ms="<<median(s.wall)
                 <<" effective_GFLOPS="<<2.*m*n*k/(ms*1e6)<<"\n";
    }
    // If baseline is within 3% of the fastest, prefer the stable baseline.
    if(baseTime>0&&baseTime<=best*1.03){winner=0;best=baseTime;}
    std::cout<<"selected_variant="<<winner<<" selected_ms="<<best;
    if(baseTime>0)std::cout<<" speedup_vs_baseline="<<baseTime/best;
    std::cout<<"\n";e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){if(std::string(e.what())=="Requested subgroup unsupported"){std::cout<<"SKIP: requested subgroup unsupported\n";return 77;}std::cerr<<e.what()<<"\n";return 1;}}
