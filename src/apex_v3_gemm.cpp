// Apex Tech V3 GEMM validation and benchmark tool.
//   biocompute_apex_v3_gemm test  shader_dir device
//   biocompute_apex_v3_gemm bench shader_dir device [repeats] [--sinclair | M N K flags]
//   biocompute_apex_v3_gemm variant shader_dir device file.spv BM BN SPLIT subgroup repeats M N K flags [fp16]
//   biocompute_apex_v3_gemm matrix shader_dir device [repeats] [--sinclair | M N K flags]
//   biocompute_apex_v3_gemm epilogue shader_dir device file.spv BM BN fp32|fp16 ops repeats M N K flags
// epilogue: validates an Apex Compiler kernel with a fused epilogue (ops = comma list of
//       bias,gelu,relu,residual applied in order; D buffer = [bias(n) | residual(m*n)]) against
//       an independent double-precision reference, and times it.
// matrix: Apex Matrix V1 probe. Tries VK_KHR_cooperative_matrix FP16 at wave32 and wave64,
//       validates against an FP32-accumulated reference and times it beside the best V3.1 FP16
//       and V3 FP32 kernels on the same shape. Prints a keep/disable verdict per shape.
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
    // V3.1 packed FP16: inputs on a 1/64 grid are exact in binary16, so the double reference is exact
    // for the FP32-accumulating kernels; FP16-accumulating kernels are held to a K-scaled bound.
    if(e.loadV31Half(dir)){
        for(auto cs:cases){
            U m=cs.m,n=cs.n,k=cs.k;
            auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),bias=e.floats(n);
            auto pa=e.floats((size_t(m)*k+1)/2),pb=e.floats((size_t(k)*n+1)/2);
            Vec av(size_t(m)*k),bv(size_t(k)*n),dv=randomVec(n,rng);
            std::uniform_int_distribution<int> grid(-64,64);
            for(auto& x:av)x=grid(rng)/64.f;for(auto& x:bv)x=grid(rng)/64.f;
            e.upload(a,av);e.upload(b,bv);e.upload(bias,dv);e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.submit();
            for(U flags=0;flags<8;++flags){
                auto ref=reference(av,bv,dv,m,n,k,flags);double rms=0;for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
                for(U config=0;config<Engine::kHalfConfigs;++config){
                    e.begin();e.poison(c);e.barrier();e.v31HalfGemm(pa,pb,c,bias,m,n,k,flags,config);e.barrier();e.submit();
                    auto got=e.download(c);std::string what=std::to_string(m)+"x"+std::to_string(n)+"x"+std::to_string(k)+"_f"+std::to_string(flags)+"_h"+std::to_string(config);
                    if(!Engine::halfShape(config).f16acc){check(got,ref,k,what);continue;}
                    double worst=0,sq=0;for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);req(std::isfinite(got[i]),"V3.1 FP16 nonfinite");worst=std::max(worst,err);sq+=err*err;}
                    double relRms=std::sqrt(sq/got.size())/std::max(rms,1e-12);
                    // FP16 accumulation over chunks of 16: error grows ~sqrt(k/16) chunk roundings.
                    double bound=4e-3*std::sqrt(double(k)/16+1)*std::max(1.0,rms);
                    if(worst>bound)throw std::runtime_error("V3.1 FP16-accumulate error above bound: "+what+" worst "+std::to_string(worst)+" bound "+std::to_string(bound));
                    std::cout<<"v31_f16acc_check="<<what<<" max_abs_error="<<worst<<" rel_rms_error="<<relRms<<" bound="<<bound<<"\n";
                }
            }
        }
        std::cout<<"v31_fp16_configurations="<<Engine::kHalfConfigs<<"\n";
    }else std::cout<<"v31_fp16=SKIP (shaderFloat16 not exposed)\n";
    // Misaligned shapes must be rejected, never silently computed.
    {auto a=e.floats(64),b=e.floats(64),c=e.floats(64);bool threw=false;
     try{e.begin();e.v3Gemm(a,b,c,a,4,6,4,0,0);}catch(const std::exception&){threw=true;}
     req(threw,"V3 GEMM accepted a misaligned shape");std::cout<<"v3_misaligned_rejected=1\n";}
    std::cout<<"v3_configurations="<<available<<"\nPASS\n";return 0;
}
struct Timed{double ms;bool gpu;double mad=0;};
static double relMad(const std::vector<double>& x,double med){if(x.empty()||med<=0)return 0;std::vector<double> d;for(double v:x)d.push_back(std::abs(v-med));return median(d)/med;}
Timed timeIt(Engine& e,U repeats,const std::function<void()>& run){
    std::vector<double> gpu,wall;
    for(U rep=0;rep<repeats+1;++rep){e.begin();e.startTime();run();e.endTime();e.barrier();auto t=e.submit(true);if(rep){wall.push_back(t[0]);if(t[1]>0)gpu.push_back(t[1]);}}
    auto& src=gpu.empty()?wall:gpu;double med=median(src);return Timed{med,!gpu.empty(),relMad(src,med)};
}
// FP16 rows for one shape. Inputs are the FP32 operands rounded to binary16 by the pack kernel.
// Reference: FP32-accumulated product of the same halves (apex_v2_half), so the reported error
// isolates accumulation, not input rounding.
void halfRows(Engine& e,size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,U repeats,std::mt19937&){
    auto pa=e.floats((size_t(m)*k+1)/2),pb=e.floats((size_t(k)*n+1)/2);
    e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.dispatch(136,{pa,pb,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);e.barrier();e.submit();
    Vec ref=e.download(c);double rms=0;for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
    auto row=[&](const std::string& name,const std::string& precision,const std::function<void()>& run){
        auto t=timeIt(e,repeats,run);Vec got=e.download(c);double worst=0,sq=0;bool finite=true;
        for(size_t i=0;i<got.size();++i){if(!std::isfinite(got[i])){finite=false;continue;}double err=std::abs(double(got[i])-ref[i]);worst=std::max(worst,err);sq+=err*err;}
        double relRms=std::sqrt(sq/got.size())/std::max(rms,1e-12);
        bool valid=finite&&(precision=="fp16_acc16"?relRms<=5e-3&&worst<=0.05*std::max(rms,1e-6)*8:worst<=1e-3+1e-3*rms);
        std::cout<<"{\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"flags\":"<<flags<<",\"precision\":\""<<precision<<"\",\"kernel\":\""<<name<<"\",\"valid\":"<<(valid?"true":"false")
                 <<",\"max_abs_error\":"<<worst<<",\"rel_rms_error\":"<<relRms<<",\"timing\":\""<<(t.gpu?"gpu_timestamp":"host_submit")<<"\",\"median_ms\":"<<t.ms<<",\"relative_mad\":"<<t.mad<<",\"samples\":"<<repeats
                 <<",\"gflops\":"<<(t.ms>0?2.0*m*n*k/(t.ms*1e6):0)<<"}"<<std::endl;
    };
    row("v2_half_unpack","fp16_acc32",[&]{e.dispatch(136,{pa,pb,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);});
    for(U config=0;config<Engine::kHalfConfigs;++config){auto sh=Engine::halfShape(config);
        row("v31_f16_"+std::to_string(sh.bm)+"x"+std::to_string(sh.bn)+(sh.f16acc?"_acc16":"_acc32"),sh.f16acc?"fp16_acc16":"fp16_acc32",[&,config]{e.v31HalfGemm(pa,pb,c,bias,m,n,k,flags,config);});}
}
int bench(const std::filesystem::path& dir,U device,U repeats,std::vector<std::array<U,4>> shapes){
    Engine e;e.init(device,dir,64u*1024*1024,true);e.setDescriptorReuse(true);
    e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,135,"apex_v2_vector.spv");
    bool v22=e.supportsV22Gemm();if(v22){e.loadExtra(dir,144,"apex_v22_gemm32x64.spv");e.loadExtra(dir,145,"apex_v22_gemm64x64.spv");}
    U v3=e.loadV3(dir);bool half=e.loadV31Half(dir)>0;e.loadExtra(dir,136,"apex_v2_half.spv");
    std::cout<<"tuning_identity="<<e.tuningIdentity()<<" v31_fp16="<<half<<"\n";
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
            double ms=gpu.empty()?median(wall):median(gpu),mad=relMad(gpu.empty()?wall:gpu,ms);
            std::cout<<"{\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"flags\":"<<flags<<",\"precision\":\"fp32\",\"kernel\":\""<<cand.name<<"\",\"valid\":"<<(valid?"true":"false")
                     <<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(gpu.empty()?"host_submit":"gpu_timestamp")<<"\",\"median_ms\":"<<ms<<",\"relative_mad\":"<<mad<<",\"samples\":"<<(gpu.empty()?wall:gpu).size()
                     <<",\"gflops\":"<<(ms>0?2.0*m*n*k/(ms*1e6):0)<<"}"<<std::endl;
        }
        if(half)halfRows(e,a,b,c,bias,m,n,k,flags,repeats,rng);
    }
    std::cout<<"PASS\n";return 0;
}
}

int variant(const std::filesystem::path& dir,U device,char** argv,bool fp16=false){
    std::filesystem::path spv=argv[4];
    U bm=parse(argv[5],256),bn=parse(argv[6],256),split=parse(argv[7],16),subgroup=parse(argv[8],128),repeats=parse(argv[9],1000);
    U m=parse(argv[10],65536),n=parse(argv[11],65536),k=parse(argv[12],65536),flags=parse(argv[13],7);
    req(bm&&bn&&split&&repeats&&m&&n&&k&&Engine::v3Aligned(m,n,k,flags)&&k>=split,"Invalid variant arguments");
    Engine e;e.allowVariantSubgroups();e.init(device,dir,64u*1024*1024,true);e.setDescriptorReuse(true);
    e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,136,"apex_v2_half.spv");if(split>1)e.loadExtra(dir,159,"apex_v3_split_reduce.spv");
    req(!fp16||split==1,"FP16 variants do not support split-K");
    if(!e.loadVariant(spv,161,subgroup)){std::cout<<"{\"supported\":false,\"reason\":\"pipeline or subgroup size rejected by device\"}\n";return 77;}
    std::mt19937 rng(23);
    auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),bias=e.floats(n),scratch=e.floats(size_t(split)*m*n);
    e.upload(a,randomVec(size_t(m)*k,rng));e.upload(b,randomVec(size_t(k)*n,rng));e.upload(bias,randomVec(n,rng));
    size_t pa=a,pb=b;
    if(fp16){pa=e.floats((size_t(m)*k+1)/2);pb=e.floats((size_t(k)*n+1)/2);e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.submit();}
    e.begin();if(fp16)e.dispatch(136,{pa,pb,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);else e.dispatch(132,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);e.barrier();e.submit();Vec ref=e.download(c);
    double rms=0;for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
    U rows=(m+bm-1)/bm,cols=(n+bn-1)/bn;
    auto run=[&]{
        if(fp16){e.dispatch(161,{pa,pb,c,bias},{m,n,k,flags},cols,rows);return;}
        if(split==1){e.dispatch(161,{a,b,c,bias},{m,n,k,flags},cols,rows);return;}
        e.dispatch(161,{a,b,scratch,bias},{m,n,k,flags&3},cols,rows*split);e.computeBarrier();
        e.dispatch(159,{scratch,scratch,c,bias},{m,n,split,flags&4},e.v2Groups(uint64_t(m)*n/4));
    };
    std::vector<double> gpu,wall;
    for(U rep=0;rep<repeats+1;++rep){e.begin();if(!rep){e.poison(c);e.barrier();}e.startTime();run();e.endTime();e.barrier();auto t=e.submit(true);if(rep){wall.push_back(t[0]);if(t[1]>0)gpu.push_back(t[1]);}}
    Vec got=e.download(c);bool valid=true;double worst=0,sq=0;
    for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);if(!std::isfinite(got[i])){valid=false;continue;}worst=std::max(worst,err);sq+=err*err;}
    double relRms=std::sqrt(sq/got.size())/std::max(rms,1e-12);
    // FP32/FP16-accumulate-in-FP32: elementwise bound. FP16 accumulation: relative RMS bound.
    if(valid)valid=fp16?relRms<=5e-3&&worst<=0.4*std::max(rms,1e-6):worst<=1e-3+1e-3*rms;
    double ms=gpu.empty()?median(wall):median(gpu),gflops=ms>0?2.0*m*n*k/(ms*1e6):0;
    std::ostringstream samples;samples<<"[";auto& src=gpu.empty()?wall:gpu;for(size_t i=0;i<src.size();++i)samples<<(i?",":"")<<src[i];samples<<"]";
    std::cout<<"{\"supported\":true,\"valid\":"<<(valid?"true":"false")<<",\"precision\":\""<<(fp16?"fp16":"fp32")<<"\",\"rel_rms_error\":"<<relRms<<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(gpu.empty()?"host_submit":"gpu_timestamp")<<"\",\"median_ms\":"<<ms<<",\"samples_ms\":"<<samples.str()<<",\"gflops\":"<<gflops<<",\"tuning_identity\":\""<<e.tuningIdentity()<<"\"}\n";
    if(valid&&gflops>0)std::cout<<"CATALYST_METRICS {\"gflops\":"<<gflops<<",\"flops\":"<<2.0*m*n*k<<"}\n";
    return valid?0:2;
}

// Apex Matrix V1 probe: cooperative matrix FP16 vs V3.1 FP16 and V3 FP32, per shape and wave size.
int matrix(const std::filesystem::path& dir,U device,U repeats,std::vector<std::array<U,4>> shapes){
    Engine base;base.init(device,dir,64u*1024*1024,true);base.setDescriptorReuse(true);
    base.loadExtra(dir,132,"apex_v2_gemm.spv");base.loadExtra(dir,136,"apex_v2_half.spv");base.loadV3(dir);bool half=base.loadV31Half(dir)>0;
    std::cout<<"tuning_identity="<<base.tuningIdentity()<<"\n";
    std::mt19937 rng(31);
    struct Shape{U m,n,k,flags;double fp32ms=0,f16ms=0;Vec av,bv;};
    std::vector<Shape> list;
    for(auto s:shapes){Shape x{s[0],s[1],s[2],s[3]&3};x.av=randomVec(size_t(x.m)*x.k,rng);x.bv=randomVec(size_t(x.k)*x.n,rng);list.push_back(x);}
    // Conventional baselines on the normal engine.
    for(auto& s:list){U m=s.m,n=s.n,k=s.k,f=s.flags;
        auto a=base.floats(size_t(m)*k),b=base.floats(size_t(k)*n),c=base.floats(size_t(m)*n),pa=base.floats((size_t(m)*k+1)/2),pb=base.floats((size_t(k)*n+1)/2);
        base.upload(a,s.av);base.upload(b,s.bv);base.begin();base.pack(a,pa,m*k);base.pack(b,pb,k*n);base.barrier();base.submit();
        double best=1e30;for(U cfg=0;cfg<Engine::kV3Configs;++cfg)if(base.hasV3(cfg)&&Engine::v3Shape(cfg).split==1&&Engine::v3Aligned(m,n,k,f))best=std::min(best,timeIt(base,repeats,[&]{base.v3Gemm(a,b,c,a,m,n,k,f,cfg);}).ms);
        s.fp32ms=best;best=1e30;
        if(half)for(U cfg=0;cfg<Engine::kHalfConfigs;++cfg)if(Engine::v3Aligned(m,n,k,f))best=std::min(best,timeIt(base,repeats,[&]{base.v31HalfGemm(pa,pb,c,a,m,n,k,f,cfg);}).ms);
        s.f16ms=half?best:0;
    }
    bool anyKeep=false;
    for(U wave:{32u,64u}){
        try{
            Engine e;e.init(device,dir,64u*1024*1024,false,wave,true,0,16);e.setDescriptorReuse(true);
            e.loadExtra(dir,136,"apex_v2_half.spv");
            std::string name="apex_v31_matrix_w"+std::to_string(wave)+".spv";
            req(e.loadVariant(dir/name,170,wave),"Matrix pipeline rejected");
            for(auto& s:list){U m=s.m,n=s.n,k=s.k,f=s.flags;
                bool fits=m%32==0&&n%32==0&&k%16==0;
                if(!fits){std::cout<<"{\"matrix\":true,\"wave\":"<<wave<<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"supported\":false,\"reason\":\"shape not a multiple of 32x32x16\"}"<<std::endl;continue;}
                auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),pa=e.floats((size_t(m)*k+1)/2),pb=e.floats((size_t(k)*n+1)/2);
                e.upload(a,s.av);e.upload(b,s.bv);e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.dispatch(136,{pa,pb,c,a},{m,n,k,f},(n+31)/32,(m+31)/32);e.barrier();e.submit();
                Vec ref=e.download(c);double rms=0;for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
                e.begin();e.poison(c);e.barrier();e.submit();
                auto t=timeIt(e,repeats,[&]{e.dispatch(170,{pa,pb,c,a},{m,n,k,f},n/32,m/32);});
                Vec got=e.download(c);double worst=0;bool finite=true;for(size_t i=0;i<got.size();++i){if(!std::isfinite(got[i]))finite=false;else worst=std::max(worst,std::abs(double(got[i])-ref[i]));}
                bool valid=finite&&worst<=1e-3+1e-3*rms;
                double best=std::min(s.fp32ms,s.f16ms>0?s.f16ms:1e30);bool keep=valid&&t.ms>0&&t.ms<best*0.97;anyKeep|=keep;
                std::cout<<"{\"matrix\":true,\"wave\":"<<wave<<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"flags\":"<<f<<",\"precision\":\"fp16_matrix\",\"supported\":true,\"valid\":"<<(valid?"true":"false")
                         <<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(t.gpu?"gpu_timestamp":"host_submit")<<"\",\"median_ms\":"<<t.ms<<",\"gflops\":"<<(t.ms>0?2.0*m*n*k/(t.ms*1e6):0)
                         <<",\"best_fp32_ms\":"<<s.fp32ms<<",\"best_fp16_ms\":"<<s.f16ms<<",\"verdict\":\""<<(keep?"keep":!valid?"disable_incorrect":"disable_slower")<<"\"}"<<std::endl;
            }
        }catch(const std::exception& ex){
            std::cout<<"{\"matrix\":true,\"wave\":"<<wave<<",\"supported\":false,\"reason\":\""<<ex.what()<<"\",\"verdict\":\"disable_unsupported\"}"<<std::endl;
        }
    }
    std::cout<<"matrix_verdict="<<(anyKeep?"keep_for_some_shapes":"disable")<<"\nPASS\n";return 0;
}

int epilogue(const std::filesystem::path& dir,U device,char** argv){
    std::filesystem::path spv=argv[4];U bm=parse(argv[5],256),bn=parse(argv[6],256);std::string precision=argv[7],ops=argv[8];
    U repeats=parse(argv[9],1000),m=parse(argv[10],65536),n=parse(argv[11],65536),k=parse(argv[12],65536),flags=parse(argv[13],3);
    bool acc16=precision=="fp16_acc16";if(acc16)precision="fp16";
    req((precision=="fp32"||precision=="fp16")&&repeats&&Engine::v3Aligned(m,n,k,flags),"Invalid epilogue arguments");
    std::vector<std::string> list;{std::stringstream ss(ops);std::string x;while(std::getline(ss,x,','))if(!x.empty()&&x!="none"){req(x=="bias"||x=="gelu"||x=="relu"||x=="residual","Unknown epilogue op");list.push_back(x);}}
    Engine e;e.init(device,dir,64u*1024*1024,true);e.setDescriptorReuse(true);
    if(!e.loadVariant(spv,161)){std::cout<<"{\"supported\":false}\n";return 77;}
    std::mt19937 rng(41);Vec av(size_t(m)*k),bv(size_t(k)*n),dv(size_t(n)+size_t(m)*n);
    if(precision=="fp16"){std::uniform_int_distribution<int> g(-64,64);for(auto& x:av)x=g(rng)/64.f;for(auto& x:bv)x=g(rng)/64.f;}
    else{av=randomVec(av.size(),rng);bv=randomVec(bv.size(),rng);}
    for(auto& x:dv)x=std::uniform_real_distribution<float>(-1,1)(rng);
    auto a=e.floats(av.size()),b=e.floats(bv.size()),c=e.floats(size_t(m)*n),d=e.floats(dv.size());e.upload(a,av);e.upload(b,bv);e.upload(d,dv);
    size_t ia=a,ib=b;if(precision=="fp16"){ia=e.floats((av.size()+1)/2);ib=e.floats((bv.size()+1)/2);e.begin();e.pack(a,ia,U(av.size()));e.pack(b,ib,U(bv.size()));e.barrier();e.submit();}
    Vec ref(size_t(m)*n);
    for(U i=0;i<m;++i)for(U j=0;j<n;++j){double s=0;for(U t=0;t<k;++t){double x=(flags&1)?av[size_t(t)*m+i]:av[size_t(i)*k+t],y=(flags&2)?bv[size_t(j)*k+t]:bv[size_t(t)*n+j];s+=x*y;}
        for(auto& op:list){if(op=="bias")s+=dv[j];else if(op=="gelu")s=0.5*s*(1+std::erf(s/std::sqrt(2.0)));else if(op=="relu")s=std::max(s,0.0);else s+=dv[n+size_t(i)*n+j];}
        ref[size_t(i)*n+j]=float(s);}
    auto run=[&]{e.dispatch(161,{ia,ib,c,d},{m,n,k,flags},(n+bn-1)/bn,(m+bm-1)/bm);};
    e.begin();e.poison(c);e.barrier();e.submit();
    std::vector<double> gpu,wall;for(U rep=0;rep<repeats+1;++rep){e.begin();e.startTime();run();e.endTime();e.barrier();auto t=e.submit(true);if(rep){wall.push_back(t[0]);if(t[1]>0)gpu.push_back(t[1]);}}
    Vec got=e.download(c);double worst=0,sq=0,rms=0;bool valid=true;
    for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
    for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);if(!std::isfinite(got[i])){valid=false;continue;}sq+=err*err;worst=std::max(worst,err);if(!acc16&&err>2e-4*std::sqrt(double(k))+1e-4*std::abs(ref[i]))valid=false;}
    double relRms=std::sqrt(sq/got.size())/std::max(rms,1e-12);
    if(acc16&&relRms>5e-3)valid=false; // chunked FP16 accumulation: same relative-RMS gate as the rest of V3.1
    double ms=gpu.empty()?median(wall):median(gpu);
    std::cout<<"{\"supported\":true,\"valid\":"<<(valid?"true":"false")<<",\"precision\":\""<<precision<<"\",\"accumulation\":\""<<(acc16?"fp16":"fp32")<<"\",\"ops\":\""<<ops<<"\",\"rel_rms_error\":"<<relRms<<",\"max_abs_error\":"<<worst<<",\"timing\":\""<<(gpu.empty()?"host_submit":"gpu_timestamp")<<"\",\"median_ms\":"<<ms<<",\"gflops\":"<<(ms>0?2.0*m*n*k/(ms*1e6):0)<<"}\n";
    return valid?0:2;
}

int main(int argc,char** argv){try{
    req(argc>=4,"Usage: biocompute_apex_v3_gemm test|bench shader_dir device [repeats] [--sinclair | M N K flags]");
    std::string mode=argv[1];std::filesystem::path dir=argv[2];U device=parse(argv[3],1024);
    if(mode=="test")return test(dir,device);
    if(mode=="variant"){req(argc==14||argc==15,"variant needs: shader_dir device file.spv BM BN SPLIT subgroup repeats M N K flags [fp16]");return variant(dir,device,argv,argc==15&&std::string(argv[14])=="fp16");}
    if(mode=="epilogue"){req(argc==14,"epilogue needs: shader_dir device file.spv BM BN fp32|fp16 ops repeats M N K flags");return epilogue(dir,device,argv);}
    req(mode=="bench"||mode=="matrix","Unknown mode");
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
    if(mode=="matrix")return matrix(dir,device,repeats,shapes);
    return bench(dir,device,repeats,shapes);
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
