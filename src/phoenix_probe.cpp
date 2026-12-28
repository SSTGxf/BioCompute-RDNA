// Apex Tech V4.2 Phoenix hardware probe.
//
//   biocompute_phoenix_probe shader_dir device [--model tiny|54|147] [--reps N] [--mib N] [--experimental]
//
// Physical measurements on the selected adapter (labelled source=gpu_timestamps or wall):
//  * host-to-device and device-to-host copy bandwidth through host-visible staging
//    (this is the PCIe path; the reported figure includes driver and queue overhead),
//  * device-local copy bandwidth (read + write bytes, VRAM traffic),
//  * every loaded Phoenix GEMM V5 kernel and the V3 FP32 kernels on the Sinclair GEMM shapes,
//    each validated against the FP32-accumulating reference before its time is reported.
// One `probe_*` line per measurement; a JSON object per GEMM result for machine parsing.
#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"

int main(int argc,char** argv){try{
    req(argc>=3,"Usage: biocompute_phoenix_probe shader_dir device [--model 54|147] [--reps N] [--mib N] [--experimental]");
    std::filesystem::path dir=argv[1];U device=parse(argv[2],1024),model=54,reps=10,mib=256;bool experimental=false;
    for(int i=3;i<argc;++i){std::string a=argv[i];
        if(a=="--model"&&i+1<argc){std::string v=argv[++i];model=v=="tiny"?0:parse(v.c_str(),1000);}else if(a=="--reps"&&i+1<argc)reps=parse(argv[++i],1000);
        else if(a=="--mib"&&i+1<argc)mib=parse(argv[++i],4096);else if(a=="--experimental")experimental=true;else throw std::runtime_error("Unknown argument: "+a);}
    req((model==0||model==54||model==147)&&reps>=1&&mib>=1,"Invalid probe arguments");
    // tiny = functional check on software Vulkan; 54/147 = the Sinclair GEMM shapes.
    const U D=model==0?64:model==54?640:1024,H=4*D,V=model==0?512:8000,R=model==0?128:1024;
    Engine e;e.init(device,dir,VkDeviceSize(std::max<U>(mib,64))<<20,true);
    std::cout<<"probe_model="<<model<<" probe_reps="<<reps<<" tuning_identity="<<e.tuningIdentity()<<"\n";
    // ---- Bandwidth -----------------------------------------------------------------------
    {
        const VkDeviceSize bytes=VkDeviceSize(mib)<<20;size_t host=e.hostBuffer(bytes),devA=e.floats(size_t(bytes/4)),devB=e.floats(size_t(bytes/4));
        auto timed=[&](size_t src,size_t dst){std::vector<double> t;for(U r=0;r<=reps;++r){auto s=std::chrono::steady_clock::now();e.transferBegin(0);e.transferCopy(0,src,0,dst,0,bytes);e.transferSubmit(0);e.transferDone(0,true);if(r)t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-s).count());}return median(t);};
        double h2d=timed(host,devA),d2h=timed(devA,host);
        std::vector<double> gpu;for(U r=0;r<=reps;++r){e.begin();e.startTime();e.copy(devA,devB,bytes);e.endTime();auto t=e.submit(true);if(r)gpu.push_back(t[1]>0?t[1]/1e3:t[0]/1e3);}
        double vram=median(gpu);
        std::cout<<"probe_h2d_GBps="<<bytes/h2d/1e9<<" probe_d2h_GBps="<<bytes/d2h/1e9<<" probe_transfer_bytes="<<bytes<<" probe_transfer_timing=wall_including_submit\n";
        std::cout<<"probe_vram_copy_read_write_GBps="<<2.0*bytes/vram/1e9<<" probe_vram_copy_timing="<<(gpu.empty()?"none":"gpu_timestamps_or_wall")<<"\n";
    }
    // ---- GEMMs ---------------------------------------------------------------------------
    struct Shape{U m,n,k,flags;const char* role;};
    const std::vector<Shape> shapes{{R,D,D,2,"qkv_proj_fwd"},{R,H,D,6,"mlp_up_fwd"},{R,D,H,6,"mlp_down_fwd"},{R,V,D,2,"logits_fwd"},
        {H,D,R,1,"mlp_up_wgrad"},{D,H,R,1,"mlp_down_wgrad"},{R,D,H,0,"mlp_up_dgrad"},{R,D,V,0,"head_dgrad"}};
    const bool half=e.hasNativeHalf();U loaded=half?e.loadV5Half(dir,experimental):0;
    e.loadV3(dir);e.loadExtra(dir,132,"apex_v2_gemm.spv");
    std::cout<<"probe_fp16="<<half<<" probe_v5_loaded="<<loaded<<"\n";
    std::mt19937 rng(7);std::uniform_real_distribution<float> dist(-1,1);
    for(const auto& s:shapes){
        const size_t aN=size_t(s.m)*s.k,bN=size_t(s.k)*s.n,cN=size_t(s.m)*s.n;
        size_t a=e.floats(aN),b=e.floats(bN),c=e.floats(cN),bias=e.floats(s.n),pa=e.floats((aN+1)/2),pb=e.floats((bN+1)/2),scratch=e.floats(std::min<size_t>(cN*4,size_t(4)<<20));
        Vec av(aN),bv(bN),biasv(s.n);for(auto& x:av)x=dist(rng);for(auto& x:bv)x=dist(rng);for(auto& x:biasv)x=dist(rng);
        e.upload(a,av);e.upload(b,bv);e.upload(bias,biasv);e.begin();e.pack(a,pa,U(aN));e.pack(b,pb,U(bN));e.barrier();e.submit();
        const double flops=2.0*s.m*s.n*s.k;
        auto runTimed=[&](const std::function<void()>& emit,double& ms){
            e.begin();e.poison(c);e.barrier();emit();e.barrier();e.submit();Vec out=e.download(c);std::vector<double> t;
            for(U r=0;r<=reps;++r){e.begin();e.startTime();emit();e.endTime();e.barrier();auto x=e.submit(true);if(r)t.push_back(x[1]>0?x[1]:x[0]);}
            ms=median(t);return out;};
        auto compare=[&](const Vec& got,const Vec& ref){double sq=0,rms=0;for(size_t i=0;i<ref.size();++i){if(!std::isfinite(got[i]))return double(INFINITY);double d=double(got[i])-ref[i];sq+=d*d;rms+=double(ref[i])*ref[i];}return std::sqrt(sq/ref.size())/std::max(std::sqrt(rms/ref.size()),1e-12);};
        Vec ref;double ms=0;
        if(half){int r0=Engine::v5Find("p5_64x64_t256_k16_acc32.spv");req(r0>=0&&e.hasV5(U(r0)),"Phoenix reference kernel missing");
            ref=runTimed([&]{e.v5HalfGemm(pa,pb,c,bias,s.m,s.n,s.k,s.flags,U(r0));},ms);
            for(U cfg=0;cfg<Engine::kV5Configs;++cfg){if(!e.hasV5(cfg))continue;auto& sh=Engine::v5Shape(cfg);
                Vec got=runTimed([&]{e.v5HalfGemm(pa,pb,c,bias,s.m,s.n,s.k,s.flags,cfg);},ms);double rel=compare(got,ref);bool ok=rel<=(sh.fold?5e-3:1e-5);
                std::string name(sh.name);name=name.substr(0,name.size()-4);
                std::cout<<"probe_gemm {\"family\":\"phoenix_v5\",\"kernel\":\""<<name<<"\",\"precision\":\""<<(sh.fold?"fp16_acc16":"fp16_acc32")<<"\",\"fold\":"<<sh.fold<<",\"role\":\""<<s.role<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k<<",\"flags\":"<<s.flags
                         <<",\"median_ms\":"<<ms<<",\"tflops\":"<<(ok?flops/(ms*1e-3)/1e12:0)<<",\"rel_rms\":"<<rel<<",\"status\":\""<<(ok?"ok":"rejected")<<"\",\"experimental\":"<<(sh.experimental?"true":"false")<<"}\n";}
        }
        // FP32 V3 family on unpacked operands, validated against the V2 scalar reference.
        Vec ref32=runTimed([&]{e.v2Gemm(a,b,c,bias,s.m,s.n,s.k,s.flags,false);},ms);
        for(U cfg=0;cfg<Engine::kV3Configs;++cfg){if(!e.hasV3(cfg)||!Engine::v3Aligned(s.m,s.n,s.k,s.flags))continue;auto sh=Engine::v3Shape(cfg);
            if(sh.split>1&&uint64_t(sh.split)*s.m*s.n>e.bufferBytes(scratch)/4)continue;
            Vec got=runTimed([&]{e.v3Gemm(a,b,c,bias,s.m,s.n,s.k,s.flags,cfg,scratch);},ms);double rel=compare(got,ref32);bool ok=rel<=1e-5;
            std::cout<<"probe_gemm {\"family\":\"v3_fp32\",\"kernel\":\"v3_"<<sh.bm<<"x"<<sh.bn<<(sh.split>1?"_s"+std::to_string(sh.split):"")<<"\",\"precision\":\"fp32\",\"fold\":0,\"role\":\""<<s.role<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k<<",\"flags\":"<<s.flags
                     <<",\"median_ms\":"<<ms<<",\"tflops\":"<<(ok?flops/(ms*1e-3)/1e12:0)<<",\"rel_rms\":"<<rel<<",\"status\":\""<<(ok?"ok":"rejected")<<"\",\"experimental\":false}\n";}
    }
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
