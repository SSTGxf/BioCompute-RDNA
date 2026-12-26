// Apex Tech V3 GEMM validation and benchmark tool.
//   biocompute_apex_v3_gemm test  shader_dir device
//   biocompute_apex_v3_gemm bench shader_dir device [repeats] [--sinclair | M N K flags]
//   biocompute_apex_v3_gemm variant shader_dir device file.spv BM BN SPLIT subgroup repeats M N K flags
// variant: validates and times one compiled apex_v3_gemm.comp variant (any BM/BN/TM/TN/BK/SPLIT,
//       optional required subgroup size) against the scalar reference on one shape. Used by
//       tools/catalyst_adapter.py for correctness-gated parameter sweeps. Exit 77 = unsupported.
// test: every V3 configuration and all eight layout/bias combinations against an
//       independent double-precision CPU reference, plus rejection of misaligned shapes.
// bench: GPU-timestamp timing of the V2 default, V2.2 candidates and every V3
//       configuration on the same buffers; each result is checked against the V2 scalar
//       reference before its time is reported. Output is one JSON object per line.
#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"

namespace {
Vec reference(const Vec& a,const Vec& b,const Vec& bias,U m,U n,U k,U flags){
    Vec c(size_t(m)*n);
    for(U i=0;i<m;++i)for(U j=0;j<n;++j){
        double s=0;
        for(U t=0;t<k;++t){
            double x=(flags&1)?a[size_t(t)*m+i]:a[size_t(i)*k+t];
            double y=(flags&2)?b[size_t(j)*k+t]:b[size_t(t)*n+j];
            s+=x*y;
        }
        if(flags&4)s+=bias[j];
        c[size_t(i)*n+j]=float(s);
    }
    return c;
}
void check(const Vec& got,const Vec& ref,U k,const std::string& what){
    req(got.size()==ref.size(),"V3 output size");
    double worst=0;
    for(size_t i=0;i<got.size();++i){
        double err=std::abs(double(got[i])-ref[i]);
        // FP32 accumulation over k terms of magnitude <= 1: error grows ~sqrt(k)*eps.
        double tol=2e-6*std::sqrt(double(k))*8+1e-5*std::abs(ref[i]);
        if(!std::isfinite(got[i])||err>tol)throw std::runtime_error("V3 GEMM mismatch: "+what+" index "+std::to_string(i)+" got "+std::to_string(got[i])+" ref "+std::to_string(ref[i]));
        worst=std::max(worst,err);
    }
    std::cout<<"v3_check="<<what<<" max_abs_error="<<worst<<"\n";
}
int test(const std::filesystem::path& dir,U device){
    Engine e;e.init(device,dir,16u*1024*1024,true);e.setDescriptorReuse(true);
    U available=e.loadV3(dir);
    if(!available){std::cout<<"SKIP: device limits below V3 GEMM requirements\n";return 77;}
    std::mt19937 rng(7);
    struct Case{U m,n,k;};
    // Ragged (not tile-multiple) but vec4-aligned shapes, small to multi-tile and split-K depth.
    std::vector<Case> cases{{4,4,4},{68,76,84},{200,136,264},{36,260,520}};
    for(auto cs:cases){
        U m=cs.m,n=cs.n,k=cs.k;
        auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),bias=e.floats(n),scratch=e.floats(size_t(4)*m*n);
        Vec av=randomVec(size_t(m)*k,rng),bv=randomVec(size_t(k)*n,rng),dv=randomVec(n,rng);
        e.upload(a,av);e.upload(b,bv);e.upload(bias,dv);
        for(U flags=0;flags<8;++flags){
            auto ref=reference(av,bv,dv,m,n,k,flags);
            for(U config=0;config<Engine::kV3Configs;++config){
                if(!e.hasV3(config))continue;
                e.begin();e.poison(c);e.barrier();e.v3Gemm(a,b,c,bias,m,n,k,flags,config,scratch);e.barrier();e.submit();
                check(e.download(c),ref,k,std::to_string(m)+"x"+std::to_string(n)+"x"+std::to_string(k)+"_f"+std::to_string(flags)+"_c"+std::to_string(config));
            }
        }
    }
    // Misaligned shapes must be rejected, never silently computed.
    {auto a=e.floats(64),b=e.floats(64),c=e.floats(64);bool threw=false;
     try{e.begin();e.v3Gemm(a,b,c,a,4,6,4,0,0);}catch(const std::exception&){threw=true;}
     req(threw,"V3 GEMM accepted a misaligned shape");std::cout<<"v3_misaligned_rejected=1\n";}
    std::cout<<"v3_configurations="<<available<<"\nPASS\n";return 0;
}
int bench(const std::filesystem::path& dir,U device,U repeats,std::vector<std::array<U,4>> shapes){
    Engine e;e.init(device,dir,64u*1024*1024,true);e.setDescriptorReuse(true);
    e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,135,"apex_v2_vector.spv");
    bool v22=e.supportsV22Gemm();if(v22){e.loadExtra(dir,144,"apex_v22_gemm32x64.spv");e.loadExtra(dir,145,"apex_v22_gemm64x64.spv");}
    U v3=e.loadV3(dir);
    std::mt19937 rng(11);
    for(auto shape:shapes){
        U m=shape[0],n=shape[1],k=shape[2],flags=shape[3];
        req(Engine::v3Aligned(m,n,k,flags),"Benchmark shape must satisfy the V3 alignment contract");
        auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),bias=e.floats(n),scratch=e.floats(size_t(4)*m*n);
        e.upload(a,randomVec(size_t(m)*k,rng));e.upload(b,randomVec(size_t(k)*n,rng));e.upload(bias,randomVec(n,rng));
        e.begin();e.dispatch(132,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);e.barrier();e.submit();
        Vec ref=e.download(c);
        struct Candidate{std::string name;std::function<void()> run;};
        std::vector<Candidate> list{{"v2_scalar",[&]{e.dispatch(132,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);}},
                                    {"v2_default",[&]{e.v2Gemm(a,b,c,bias,m,n,k,flags,true);}}};
        if(v22){list.push_back({"v22_32x64",[&]{e.dispatch(144,{a,b,c,bias},{m,n,k,flags},(n+63)/64,(m+31)/32);}});
                list.push_back({"v22_64x64",[&]{e.dispatch(145,{a,b,c,bias},{m,n,k,flags},(n+63)/64,(m+63)/64);}});}
        for(U config=0;config<Engine::kV3Configs&&v3;++config)if(e.hasV3(config)){
            auto sh=Engine::v3Shape(config);
            list.push_back({"v3_"+std::to_string(sh.bm)+"x"+std::to_string(sh.bn)+(sh.split>1?"_s"+std::to_string(sh.split):""),[&,config]{e.v3Gemm(a,b,c,bias,m,n,k,flags,config,scratch);}});
        }
        for(auto& cand:list){
            std::vector<double> gpu,wall;
            for(U rep=0;rep<repeats+1;++rep){
                e.begin();e.startTime();cand.run();e.endTime();e.barrier();auto t=e.submit(true);
                if(rep){wall.push_back(t[0]);if(t[1]>0)gpu.push_back(t[1]);}
            }
            Vec got=e.download(c);bool valid=true;double worst=0;
            for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);worst=std::max(worst,err);if(!std::isfinite(got[i])||err>1e-3+1e-3*std::abs(ref[i]))valid=false;}
            double ms=gpu.empty()?median(wall):median(gpu);
            std::cout<<"{\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"flags\":"<<flags<<",\"kernel\":\""<<cand.name<<"\",\"valid\":"<<(valid?"true":"false")
                     <<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(gpu.empty()?"host_submit":"gpu_timestamp")<<"\",\"median_ms\":"<<ms
                     <<",\"gflops\":"<<(ms>0?2.0*m*n*k/(ms*1e6):0)<<"}"<<std::endl;
        }
    }
    std::cout<<"PASS\n";return 0;
}
}

int variant(const std::filesystem::path& dir,U device,char** argv){
    std::filesystem::path spv=argv[4];
    U bm=parse(argv[5],256),bn=parse(argv[6],256),split=parse(argv[7],16),subgroup=parse(argv[8],128),repeats=parse(argv[9],1000);
    U m=parse(argv[10],65536),n=parse(argv[11],65536),k=parse(argv[12],65536),flags=parse(argv[13],7);
    req(bm&&bn&&split&&repeats&&m&&n&&k&&Engine::v3Aligned(m,n,k,flags)&&k>=split,"Invalid variant arguments");
    Engine e;e.allowVariantSubgroups();e.init(device,dir,64u*1024*1024,true);e.setDescriptorReuse(true);
    e.loadExtra(dir,132,"apex_v2_gemm.spv");if(split>1)e.loadExtra(dir,159,"apex_v3_split_reduce.spv");
    if(!e.loadVariant(spv,161,subgroup)){std::cout<<"{\"supported\":false,\"reason\":\"pipeline or subgroup size rejected by device\"}\n";return 77;}
    std::mt19937 rng(23);
    auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),bias=e.floats(n),scratch=e.floats(size_t(split)*m*n);
    e.upload(a,randomVec(size_t(m)*k,rng));e.upload(b,randomVec(size_t(k)*n,rng));e.upload(bias,randomVec(n,rng));
    e.begin();e.dispatch(132,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);e.barrier();e.submit();Vec ref=e.download(c);
    U rows=(m+bm-1)/bm,cols=(n+bn-1)/bn;
    auto run=[&]{
        if(split==1){e.dispatch(161,{a,b,c,bias},{m,n,k,flags},cols,rows);return;}
        e.dispatch(161,{a,b,scratch,bias},{m,n,k,flags&3},cols,rows*split);e.computeBarrier();
        e.dispatch(159,{scratch,scratch,c,bias},{m,n,split,flags&4},e.v2Groups(uint64_t(m)*n/4));
    };
    std::vector<double> gpu,wall;
    for(U rep=0;rep<repeats+1;++rep){e.begin();if(!rep){e.poison(c);e.barrier();}e.startTime();run();e.endTime();e.barrier();auto t=e.submit(true);if(rep){wall.push_back(t[0]);if(t[1]>0)gpu.push_back(t[1]);}}
    Vec got=e.download(c);bool valid=true;double worst=0;
    for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);if(!std::isfinite(got[i])||err>1e-3+1e-3*std::abs(ref[i]))valid=false;if(std::isfinite(err))worst=std::max(worst,err);}
    double ms=gpu.empty()?median(wall):median(gpu),gflops=ms>0?2.0*m*n*k/(ms*1e6):0;
    std::cout<<"{\"supported\":true,\"valid\":"<<(valid?"true":"false")<<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(gpu.empty()?"host_submit":"gpu_timestamp")<<"\",\"median_ms\":"<<ms<<",\"gflops\":"<<gflops<<"}\n";
    if(valid&&gflops>0)std::cout<<"CATALYST_METRICS {\"gflops\":"<<gflops<<",\"flops\":"<<2.0*m*n*k<<"}\n";
    return valid?0:2;
}

int main(int argc,char** argv){try{
    req(argc>=4,"Usage: biocompute_apex_v3_gemm test|bench shader_dir device [repeats] [--sinclair | M N K flags]");
    std::string mode=argv[1];std::filesystem::path dir=argv[2];U device=parse(argv[3],1024);
    if(mode=="test")return test(dir,device);
    if(mode=="variant"){req(argc==14,"variant needs: shader_dir device file.spv BM BN SPLIT subgroup repeats M N K flags");return variant(dir,device,argv);}
    req(mode=="bench","Unknown mode");
    U repeats=argc>4?parse(argv[4],1000):5;req(repeats>0,"Repeats must be positive");
    std::vector<std::array<U,4>> shapes;
    if(argc==6&&std::string(argv[5])=="--sinclair"){
        // Every GEMM in one Sinclair step (B8 T128 D640 H2560 V8000), forward and backward layouts.
        constexpr U R=1024,D=640,H=2560,V=8000;
        shapes={{R,D,D,2},{R,3*D,D,2},{R,H,D,6},{R,D,H,6},{R,V,D,2},
                {D,H,R,1},{H,D,R,1},{D,D,R,1},{3*D,D,R,1},{V,D,R,1},
                {R,H,D,0},{R,D,H,0},{R,D,D,0},{R,D,3*D,0},{R,D,V,0}};
    }else if(argc==9)shapes={{parse(argv[5],65536),parse(argv[6],65536),parse(argv[7],65536),parse(argv[8],7)}};
    else shapes={{256,256,256,0}};
    return bench(dir,device,repeats,shapes);
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
