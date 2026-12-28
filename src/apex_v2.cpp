#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <future>
#include <memory>
#include <set>
#include <sstream>
#include "phoenix_checkpoint.hpp"
#include "zero_optimizer.hpp"
struct NumericError:std::runtime_error{using std::runtime_error::runtime_error;};
struct Options {
    U v43=0,zeroThreads=1,peer=UINT32_MAX;
    bool replayAttention=false,zeroAdam=false,zeroVector=true,v6=false;
    U v4=0,accumulation=1,warmup=0,schedule=0,interval=0; float minLR=0,decay=.01f,clip=1; U v42=0,phoenixSelect=1,phoenixBudgetMs=0,scaleInit=128,scaleInterval=128,scaleMax=32768,checkpointKeep=0,checkpointChunkMiB=64;bool checkpointCached=true,phoenixGraph=true,phoenixExperimental=false,phoenixMetrics=false,checkpointV3=false;std::string phoenixArch="auto",phoenixKernel,checkpointSnapshot="auto";
    bool pooled=true,optimized=true,recompute=false,autotune=false,mixed=false,fastPath=false,profileGpu=false,fusedQkv=false,nativeHalf=false,rdna4=false,matrix=false,v22=false,asyncCheckpoint=false,deepV22=false,graphReplay=false,profileKernels=false,dynamicScale=false,apexV3=false,wholeStep=false,apexV31=false,f16Acc=false,matrixAuto=false;std::string profile; U matrixWave=32; uint64_t budget=0; std::string initial,stop,cache;
};
struct Param {
    size_t w,next,g,state; U count; std::string name; size_t acc=0,accNext=0;
};
struct Layer {
    size_t q,k,v,proj,pb,w1,b1,w2,b2,g1,bn1,g2,bn2;
    size_t x,n1,a1,Q,K,V,P,PD,C,R,n2,a2,Z,H,out;
};
struct Runtime {
    Vec batchX,batchY;
    uint64_t groupedInputs=0;
    std::unique_ptr<zero::Optimizer> cpu;
    std::vector<Vec> moments;
    uint64_t hostStateBytes=0,optimizerTransferBytes=0;
    Engine e; U B,T,D,A,L,V,R,H,P; float drop,lr; size_t dummy,halfA=0,halfB=0,qkvWeight=0,qkvOutput=0,matrixScratch=0,stepControl=0,splitScratch=0;bool nativeHalfActive=false,matrixActive=false;uint64_t matrixCalls=0,matrixFallbacks=0,qkvBackwardCalls=0;bool v22Gemm=false,v22Ping=false;U splitElements=0;U v3Count=0;bool v3Active=false;size_t v3ScratchBuf=0,optControl=0;uint64_t v3ScratchElements=0,v3Calls=0,fusedSteps=0,v31HalfCalls=0,profileCalls=0,barriersElided=0;bool v31Half=false,v31Matrix=false,pendingUnsynced=false;U v31MatrixWave=0;int64_t vramPeak=-1;std::set<std::array<U,5>> reportedKernels;std::future<double> checkpointWriter;double checkpointDiskSeconds=0,checkpointSnapshotSeconds=0,checkpointWaitSeconds=0;uint64_t asyncSnapshots=0,activationAliases=0,directSnapshots=0,scaleRetries=0;size_t directStage=0;bool directStageAttempted=false;float lossScale=1;U scaleGood=0;
    // Apex V4.2 Phoenix state.
    bool v42=false,phoenixGraphActive=false,phoenixStateReady=false;U v5Loaded=0;int phoenixForced=-1;
    std::map<std::array<U,4>,int> phoenixSelected,phoenixCached;std::map<std::array<U,4>,int> phoenixDefaults;std::string phoenixIdentity;
    uint64_t phoenixSelectSubmissions=0,v5Calls=0,phoenixMeasured=0,phoenixRejected=0,phoenixCacheHits=0,phoenixCacheRejected=0,overflowSkips=0,precisionFallbacks=0;
    size_t hostCtl=0,readback=0,selectHost=0;std::unique_ptr<CheckpointStreamV3> ckpt;std::string fallbackReason;
    std::vector<Param> params; std::vector<Layer> layers;
    size_t emb,pos,fg,fb,X,N,F,logits,losses,tokens,targets;
    size_t scores,tmp,project,ff,dx0,dx1,dy,dz,dh,dn,dr,go,dc,dq,dk,dv,dp,ddp,ds,s1,s2,dhead,dembed,norms,clip,scaled;
    U normPartialCount=0;
    std::map<size_t,size_t> weightBuffers;std::map<size_t,bool> packedValid;
    U seed=42; Options options; float baseLR=0; std::filesystem::path shaderDir; std::map<std::array<U,4>,int> selected,cachedWinners;std::string tuneIdentity;bool tuningWarm=false;
    std::mt19937 rng{42};
    size_t tensor(size_t n){return e.floats(n);}
    size_t weight(const std::string& name,U n,bool ones=false,bool zero=false){
        Param p{tensor(n),tensor(n),tensor(n),cpu?SIZE_MAX:tensor(size_t(n)*2),n,name};
        if(cpu){moments.emplace_back(size_t(n)*2,0.f);hostStateBytes+=uint64_t(n)*8;}
        Vec data(n,ones?1.f:0.f);
        if(!ones&&!zero){std::normal_distribution<float> dist(0,.02f);for(auto& x:data)x=dist(rng);}
        e.upload(p.w,data);if(options.accumulation>1){p.acc=tensor(n);p.accNext=tensor(n);}params.push_back(p);if(options.fastPath&&options.mixed&&n>=D*D){size_t id=tensor((size_t(n)+1)/2);weightBuffers[p.w]=id;weightBuffers[p.next]=id;}return params.size()-1;
    }
    size_t w(size_t i){return params.at(i).w;}
    size_t g(size_t i){return params.at(i).g;}
    void computeBarrier(){if(options.fastPath)e.computeBarrier();else e.barrier();}
    void op(U mode,size_t a,size_t b,size_t c,size_t d,U m,U n,U k,U groups){
        e.dispatch(133,{a,b,c,d},{m,n,k,mode},groups);computeBarrier();
    }
    size_t packed(size_t input,size_t scratch,U count){
        auto it=weightBuffers.find(input);if(it==weightBuffers.end()){e.pack(input,scratch,count);e.barrier();return scratch;}
        size_t id=it->second;if(!packedValid[input]){e.pack(input,id,count);e.barrier();packedValid[input]=true;}return id;
    }
    void loadWinners(){
        if(!options.fastPath||!options.autotune||options.cache.empty())return;
        uint64_t hash=14695981039346656037ull;
        std::vector<std::filesystem::path> paths;
        for(auto& entry:std::filesystem::directory_iterator(shaderDir))if(entry.is_regular_file()&&entry.path().extension()==".spv")paths.push_back(entry.path());
        std::sort(paths.begin(),paths.end());
        for(auto& path:paths){
            for(unsigned char c:path.filename().string()){hash^=c;hash*=1099511628211ull;}
            std::ifstream in(path,std::ios::binary);if(!in)return;
            char buf[8192];while(in.read(buf,sizeof(buf))||in.gcount())for(std::streamsize i=0;i<in.gcount();++i){hash^=static_cast<unsigned char>(buf[i]);hash*=1099511628211ull;}
            if(!in.eof())return;
        }
        tuneIdentity=std::string(options.apexV3?"apex-v3-1:":options.v22?"apex-v22-1:":options.rdna4?"apex-v21-rdna4-1:":"apex-v21-1:")+e.tuningIdentity()+":"+std::to_string(hash);
        std::ifstream in(options.cache+".winners");std::string header;if(!std::getline(in,header)||header!=tuneIdentity)return;
        std::array<U,4> key;int candidate;
        for(U i=0;i<4096&&in>>key[0]>>key[1]>>key[2]>>key[3]>>candidate;++i)cachedWinners[key]=candidate;
    }
    void saveWinners(){
        if(tuneIdentity.empty()||selected.empty())return;
        try{
            auto path=std::filesystem::path(options.cache+".winners"),tmp=path;tmp+=".partial";
            if(path.has_parent_path())std::filesystem::create_directories(path.parent_path());
            std::ofstream out(tmp,std::ios::trunc);out<<tuneIdentity<<"\n";
            for(auto& entry:selected){for(auto v:entry.first)out<<v<<' ';out<<entry.second<<"\n";}
            out.close();if(!out)throw std::runtime_error("winner cache write");
            std::error_code ec;std::filesystem::rename(tmp,path,ec);
            if(ec){std::filesystem::remove(path,ec);ec.clear();std::filesystem::rename(tmp,path,ec);if(ec)throw std::runtime_error(ec.message());}
        }catch(const std::exception& ex){std::cerr<<"Winner cache not saved: "<<ex.what()<<"\n";}
    }
    void matrixSelfTest(){
        constexpr U M=32,N=16,K=32;auto a=tensor(M*K),b=tensor(K*N),pa=tensor(M*K/2),pb=tensor(K*N/2),c=tensor(M*N);
        Vec av(M*K),bv(K*N),ref(M*N);
        for(U i=0;i<M;++i)for(U j=0;j<K;++j)av[i*K+j]=float(int((i*3+j*7)%17)-8)/16;
        for(U i=0;i<K;++i)for(U j=0;j<N;++j)bv[i*N+j]=float(int((i*5+j*11)%19)-9)/16;
        for(U i=0;i<M;++i)for(U j=0;j<N;++j){float x=0;for(U k=0;k<K;++k)x+=av[i*K+k]*bv[k*N+j];ref[i*N+j]=x;}
        for(U flags=0;flags<4;++flags){Vec x=av,y=bv;
            if(flags&1)for(U i=0;i<M;++i)for(U j=0;j<K;++j)x[j*M+i]=av[i*K+j];
            if(flags&2)for(U i=0;i<K;++i)for(U j=0;j<N;++j)y[j*K+i]=bv[i*N+j];
            e.upload(a,x);e.upload(b,y);e.begin();e.pack(a,pa,M*K);e.pack(b,pb,K*N);e.barrier();e.poison(c);e.barrier();e.matrixGemm(pa,pb,c,M,N,K,flags);e.barrier();e.submit();
            auto got=e.download(c);for(size_t i=0;i<got.size();++i)req(std::isfinite(got[i])&&std::abs(got[i]-ref[i])<.002f,"RDNA4 matrix self-test failed");
        }
        std::cout<<"matrix_self_test=PASS layouts=4\n";
    }
    // Apex V3 candidates offered to the autotuner for one GEMM shape.
    std::vector<int> v3Candidates(U m,U n,U k,U flags)const{
        std::vector<int> ids;if(!v3Active||!Engine::v3Aligned(m,n,k,flags))return ids;
        for(U c=0;c<Engine::kV3Configs;++c){if(!e.hasV3(c))continue;auto sh=Engine::v3Shape(c);
            if(sh.split>1&&(!v3ScratchBuf||k<64||e.v3Scratch(c,m,n)>v3ScratchElements))continue;ids.push_back(200+int(c));}
        return ids;
    }
    // Untuned V3 choice: the largest tile that still yields at least two workgroups per
    // 5700 XT CU pair (40 CUs), split-K for deep reductions with few output tiles.
    int defaultKernel(U m,U n,U k,U flags)const{
        if(!v3Active||!Engine::v3Aligned(m,n,k,flags))return options.optimized?1:0;
        auto tiles=[&](U bm,U bn){return uint64_t((m+bm-1)/bm)*((n+bn-1)/bn);};
        if(k>=2048&&tiles(64,64)<80&&v3ScratchBuf&&e.v3Scratch(5,m,n)<=v3ScratchElements)return 205;
        const U goal=options.v42?e.phoenixArch().tileGoal:options.v4&&e.isNavi21XT()?80u:40u;
        if(tiles(128,128)>=goal&&e.hasV3(3))return 203;
        if(tiles(128,64)>=goal&&e.hasV3(1))return 201;
        if(tiles(64,64)>=20||!e.hasV3(4))return 200;
        return 204;
    }
    // Offline-tuned kernel profile (tools/catalyst_adapter.py export-profile). Each entry is
    // validated against the reference kernel at first use and rejected on mismatch.
    struct ProfileEntry{bool fp16;U m,n,k,flags,bm,bn,split,subgroup,slot;std::string spv;int state=0;};
    std::vector<ProfileEntry> profileEntries;bool profileLoaded=false;
    void loadProfile(){
        if(options.profile.empty())return;
        std::ifstream in(options.profile);req(bool(in),"Kernel profile open");std::string line;
        req(std::getline(in,line)&&line=="apex-kernel-profile-1","Kernel profile header");
        req(std::getline(in,line)&&line.rfind("identity ",0)==0,"Kernel profile identity");
        if(line.substr(9)!=e.tuningIdentity()){std::cout<<"kernel_profile_rejected=identity_mismatch profile_identity="<<line.substr(9)<<"\n";return;}
        auto base=std::filesystem::path(options.profile).parent_path();U slot=200;
        while(std::getline(in,line)){
            if(line.empty()||line[0]=='#')continue;std::istringstream f(line);std::string precision,spv;ProfileEntry x{};
            req(bool(f>>precision>>x.m>>x.n>>x.k>>x.flags>>x.bm>>x.bn>>x.split>>x.subgroup>>spv)&&(precision=="fp32"||precision=="fp16"),"Kernel profile entry syntax");
            x.fp16=precision=="fp16";x.spv=(base/spv).string();
            if(x.fp16!=options.mixed||!Engine::v3Aligned(x.m,x.n,x.k,x.flags)||x.split<1||(x.fp16&&x.split!=1)||(x.split>1&&uint64_t(x.split)*x.m*x.n>v3ScratchElements)){std::cout<<"kernel_profile_skipped="<<line<<"\n";continue;}
            if(slot>=256){std::cout<<"kernel_profile_capacity=56\n";break;}
            if(!e.loadVariant(x.spv,slot,x.subgroup)){std::cout<<"kernel_profile_unsupported="<<spv<<"\n";continue;}
            if(x.split>1)e.loadExtra(shaderDir,159,"apex_v3_split_reduce.spv");
            x.slot=slot++;profileEntries.push_back(x);
        }
        profileLoaded=!profileEntries.empty();std::cout<<"kernel_profile_entries="<<profileEntries.size()<<"\n";
    }
    ProfileEntry* profileFor(U m,U n,U k,U flags,bool fp16){for(auto& x:profileEntries)if(x.fp16==fp16&&x.m==m&&x.n==n&&x.k==k&&x.flags==flags&&x.state>=0)return &x;return nullptr;}
    void emitProfile(const ProfileEntry& x,size_t a,size_t b,size_t c,size_t d){
        U rows=(x.m+x.bm-1)/x.bm,cols=(x.n+x.bn-1)/x.bn;
        if(x.split==1){e.dispatch(x.slot,{a,b,c,d},{x.m,x.n,x.k,x.flags},cols,rows);return;}
        e.dispatch(x.slot,{a,b,v3ScratchBuf,d},{x.m,x.n,x.k,x.flags&3},cols,rows*x.split);e.computeBarrier();
        e.dispatch(159,{v3ScratchBuf,v3ScratchBuf,c,d},{x.m,x.n,x.split,x.flags&4},e.v2Groups(uint64_t(x.m)*x.n/4));
    }
    // Validates one profile entry on live inputs (before graphs are recorded only).
    bool validateProfile(ProfileEntry& x,size_t a,size_t b,size_t c,size_t d,const std::function<void()>& reference){
        if(x.state)return x.state>0;
        if(tuningWarm){x.state=-1;std::cout<<"kernel_profile_rejected=late_shape "<<x.m<<"x"<<x.n<<"x"<<x.k<<"\n";return false;}
        e.submit();e.begin();reference();e.barrier();e.submit();Vec ref=e.download(c);
        e.begin();e.poison(c);e.barrier();emitProfile(x,a,b,c,d);e.barrier();e.submit();Vec got=e.download(c);
        double rms=0,sq=0,worst=0;bool finite=true;for(float v:ref)rms+=double(v)*v;rms=std::sqrt(rms/std::max<size_t>(1,ref.size()));
        for(size_t i=0;i<got.size();++i){if(!std::isfinite(got[i])){finite=false;continue;}double err=std::abs(double(got[i])-ref[i]);worst=std::max(worst,err);sq+=err*err;}
        double relRms=std::sqrt(sq/std::max<size_t>(1,got.size()))/std::max(rms,1e-12);
        bool ok=finite&&(x.fp16?relRms<=5e-3:worst<=2e-3+1e-3*rms);
        x.state=ok?1:-1;std::cout<<"kernel_profile_"<<(ok?"accepted":"rejected")<<"="<<x.m<<"x"<<x.n<<"x"<<x.k<<" flags="<<x.flags<<" precision="<<(x.fp16?"fp16":"fp32")<<" rel_rms_error="<<relRms<<"\n";
        e.begin();return ok;
    }
    void reportKernel(U m,U n,U k,U flags,const char* precision,const std::string& kernel,const char* source){
        std::array<U,5> id{m,n,k,flags,U(precision[2]=='1'?1:precision[2]=='3'?0:2)};
        if(!reportedKernels.insert(id).second)return;
        std::cout<<"runtime_kernel="<<m<<"x"<<n<<"x"<<k<<" flags="<<flags<<" precision="<<precision<<" kernel="<<kernel<<" source="<<source<<"\n";
    }
    static std::string kernelName(int id){
        if(id==0)return "v2_scalar";if(id==1)return "v2_default";if(id==100)return "v21_gemm64";if(id==101)return "v22_32x64";if(id==102)return "v22_64x64";if(id==103)return "v22_ping";if(id==104)return "v22_split4";
        if(id>=200&&id<200+int(Engine::kV3Configs)){auto s=Engine::v3Shape(U(id-200));return "v3_"+std::to_string(s.bm)+"x"+std::to_string(s.bn)+(s.split>1?"_s"+std::to_string(s.split):"");}
        return "apex_legacy_"+std::to_string(id-2);
    }
    // FP16 kernel choice for V3.1 mixed precision (same tile heuristic as defaultKernel).
    U halfKernel(U m,U n,U k)const{
        (void)k;auto tiles=[&](U bm,U bn){return uint64_t((m+bm-1)/bm)*((n+bn-1)/bn);};
        // N21 candidates based on the collaborator's GEMM measurements.
        // Config IDs are paired by tile, even = FP32 sums and odd = packed sums.
        if(options.v4&&e.isNavi21XT()){
            if(options.f16Acc)return 5;
            return tiles(128,64)>=80?2:4;
        }
        U size=tiles(128,128)>=40?0:tiles(128,64)>=40?1:2;return size*2+(options.f16Acc?1:0);
    }
    // ---- Apex V4.2 Phoenix GEMM V5 selection --------------------------------------------
    static std::string stem(const char* spv){std::string x(spv);return x.size()>4?x.substr(0,x.size()-4):x;}
    int v5Pick(const char* name)const{int i=Engine::v5Find(std::string(name)+".spv");return i>=0&&e.hasV5(U(i))?i:-1;}
    // Profile-driven default (no measurement). Packed-FP16 accumulation on RDNA 1/2 prefers
    // 64x64-class tiles: the collaborator's Navi 21 measurements (128x128 packed ~5.4 TFLOPS vs
    // 64x64 packed ~13.8) and RGA analysis of the V3.1 128x128 kernel (docs/APEX42-PHOENIX.md).
    int phoenixDefault(U m,U n,U k)const{
        (void)k;const auto& pr=e.phoenixArch();const U goal=std::max(1u,pr.tileGoal);
        auto tiles=[&](U bm,U bn){return uint64_t((m+bm-1)/bm)*((n+bn-1)/bn);};
        std::vector<const char*> order;
        if(options.f16Acc){
            // p5_64x64_t256_k16_f16 has the same code generation as the V3.1 64x64 FP16-accumulate
            // kernel the collaborator measured at ~13.8 TFLOPS on Navi 21 (RGA: 67 VGPRs, same ISA).
            if(pr.packedPreferSmallTiles)order=tiles(64,64)>=goal/2?std::vector<const char*>{"p5_64x64_t256_k16_f16","p5_64x64_t128_k16_f16","p5_64x32_t128_k16_f16"}:std::vector<const char*>{"p5_64x32_t128_k16_f16","p5_32x32_t64_k16_f16","p5_64x64_t256_k16_f16"};
            else order=tiles(128,128)>=goal?std::vector<const char*>{"p5_128x128_t256_k16_f16","p5_128x64_t256_k16_f16"}:tiles(128,64)>=goal?std::vector<const char*>{"p5_128x64_t256_k16_f16"}:std::vector<const char*>{"p5_64x64_t256_k16_f16"};
        }else{
            if(pr.arch==phoenix::Arch::N21||pr.arch==phoenix::Arch::N22)order=tiles(128,64)>=goal?std::vector<const char*>{"p5_128x64_t256_k16_acc32"}:std::vector<const char*>{"p5_64x64_t256_k16_acc32"};
            else order=tiles(128,128)>=goal?std::vector<const char*>{"p5_128x128_t256_k16_acc32"}:tiles(128,64)>=goal?std::vector<const char*>{"p5_128x64_t256_k16_acc32"}:std::vector<const char*>{"p5_64x64_t256_k16_acc32"};
        }
        for(auto* name:order){int i=v5Pick(name);if(i>=0)return i;}
        for(U i=0;i<Engine::kV5Configs;++i)if(e.hasV5(i)&&(Engine::v5Shape(i).fold>0)==options.f16Acc)return int(i);
        return -1;
    }
    std::vector<int> phoenixCandidates(int def)const{
        std::vector<int> all;for(U i=0;i<Engine::kV5Configs;++i){auto& sh=Engine::v5Shape(i);if(e.hasV5(i)&&(sh.fold>0)==options.f16Acc&&(!sh.experimental||options.phoenixSelect>=3))all.push_back(int(i));}
        if(options.phoenixSelect>=2){
            auto it=std::find(all.begin(),all.end(),def);
            if(it!=all.end())std::rotate(all.begin(),it,it+1);
            return all;
        }
        // Quick mode: the default plus the kernels with the best RGA 2.12 instruction density
        // and no spills on gfx1010/1030/1031 (docs/evidence/phoenix-rga-20261228.md).
        static const char* packedRank[]={"p5_64x64_t128_k32_f32","p5_64x64_t128_k16_f16","p5_128x64_t256_k16_f16","p5_64x64_t256_k16_f16","p5_64x32_t128_k16_f16"};
        static const char* mixedRank[]={"p5_64x64_t128_k16_acc32","p5_128x64_t256_k16_acc32","p5_128x128_t256_k16_acc32","p5_64x64_t256_k16_acc32","p5_64x32_t128_k16_acc32"};
        std::vector<int> out{def};
        for(const char* name:options.f16Acc?packedRank:mixedRank){int i=v5Pick(name);if(i>=0&&i!=def&&out.size()<4)out.push_back(i);}
        return out;
    }
    void phoenixLoadCache(){
        if(options.cache.empty()||!v42||!options.mixed)return;
        uint64_t hash=14695981039346656037ull;
        for(U i=0;i<Engine::kV5Configs;++i){auto path=(options.v6?shaderDir/"v6":shaderDir)/Engine::v5Shape(i).name;std::ifstream in(path,std::ios::binary);if(!in)continue;char buf[8192];while(in.read(buf,sizeof(buf))||in.gcount())for(std::streamsize j=0;j<in.gcount();++j){hash^=static_cast<unsigned char>(buf[j]);hash*=1099511628211ull;}}
        std::ostringstream id;id<<"phoenix-select-1|"<<e.tuningIdentity()<<"|"<<e.driverIdentity()<<"|arch="<<e.phoenixArch().key<<"|shaders="<<std::hex<<hash<<std::dec<<"|precision="<<(options.f16Acc?"packed16":"mixed32")<<"|select="<<options.phoenixSelect<<"|experimental="<<options.phoenixExperimental;
        phoenixIdentity=id.str();
        std::ifstream in(options.cache+".phoenix");std::string header;
        if(!in){std::cout<<"phoenix_cache=empty\n";return;}
        if(!std::getline(in,header)||header!=phoenixIdentity){std::cout<<"phoenix_cache=stale_invalidated\n";return;}
        std::array<U,4> key;std::string name;
        for(U i=0;i<4096&&in>>key[0]>>key[1]>>key[2]>>key[3]>>name;++i){int cfg=Engine::v5Find(name+".spv");if(cfg>=0&&e.hasV5(U(cfg)))phoenixCached[key]=cfg;}
        std::cout<<"phoenix_cache=loaded entries="<<phoenixCached.size()<<"\n";
    }
    void phoenixSaveCache(){
        if(phoenixIdentity.empty()||phoenixSelected.empty())return;
        try{auto path=std::filesystem::path(options.cache+".phoenix"),tmp=path;tmp+=".partial";
            if(path.has_parent_path())std::filesystem::create_directories(path.parent_path());
            std::ofstream out(tmp,std::ios::trunc);out<<phoenixIdentity<<"\n";
            for(auto& x:phoenixSelected)out<<x.first[0]<<' '<<x.first[1]<<' '<<x.first[2]<<' '<<x.first[3]<<' '<<stem(Engine::v5Shape(U(x.second)).name)<<"\n";
            out.close();if(!out)throw std::runtime_error("phoenix cache write");
            std::error_code ec;std::filesystem::rename(tmp,path,ec);if(ec){std::filesystem::remove(path,ec);ec.clear();std::filesystem::rename(tmp,path,ec);if(ec)throw std::runtime_error(ec.message());}
        }catch(const std::exception& ex){std::cerr<<"Phoenix cache not saved: "<<ex.what()<<"\n";}
    }
    std::map<std::array<U,4>,std::string> phoenixSource;double phoenixSelectSeconds=0;bool phoenixBudgetHit=false;
    // Explicit selection wall-time budget in seconds: quick 60, standard 300, exhaustive 1800,
    // or phoenix_select_budget_ms. Checked before each shape is measured.
    double phoenixBudget()const{return options.phoenixBudgetMs?options.phoenixBudgetMs/1000.0:options.phoenixSelect>=3?1800.0:options.phoenixSelect==2?300.0:60.0;}
    // Chooses the V5 kernel for one half GEMM shape. Before tuning warm-up completes, every
    // choice is validated on live inputs against the FP32-accumulating 64x64 reference; packed
    // candidates must stay finite and within 5e-3 relative RMS, FP32-accumulating ones within
    // 1e-5. Measured winners must beat the profile default by 3%.
    int phoenixChoose(U m,U n,U k,U flags,size_t pa,size_t pb,size_t c,size_t d){
        std::array<U,4> key{m,n,k,flags};
        if(auto it=phoenixSelected.find(key);it!=phoenixSelected.end())return it->second;
        int def=phoenixForced>=0?phoenixForced:phoenixDefault(m,n,k);req(def>=0,"No Phoenix V5 kernel loaded for this precision");
        phoenixDefaults[key]=def;
        if(tuningWarm){phoenixSelected[key]=def;phoenixSource[key]="late_default";std::cout<<"phoenix_late_shape="<<m<<"x"<<n<<"x"<<k<<" kernel="<<stem(Engine::v5Shape(U(def)).name)<<"\n";return def;}
        int ref=v5Pick("p5_64x64_t256_k16_acc32");req(ref>=0,"Phoenix reference kernel missing");
        e.submit();const auto submissionsBefore=e.submissionCount();
        // One submission per candidate: a correctness run into a poisoned output, `reps` timed
        // repetitions between two timestamps, and an in-command copy to a mapped host buffer.
        if(!selectHost||e.bufferBytes(selectHost)<e.bufferBytes(c))selectHost=e.hostBuffer(std::max<VkDeviceSize>(e.bufferBytes(c),selectHost?e.bufferBytes(selectHost):0));
        auto measure=[&](int cfg,U reps,double& ms){
            e.begin();e.poison(c);e.barrier();e.v5HalfGemm(pa,pb,c,d,m,n,k,flags,U(cfg));e.barrier();
            if(reps){e.startTime();for(U r=0;r<reps;++r){e.v5HalfGemm(pa,pb,c,d,m,n,k,flags,U(cfg));e.barrier();}e.endTime();}
            e.copyToHost(c,selectHost,0);auto t=e.submit(reps>0);ms=reps?(t[1]>0?t[1]:t[0])/reps:0;
            Vec out(size_t(e.bufferBytes(c)/4));std::memcpy(out.data(),e.mapped(selectHost),out.size()*4);return out;
        };
        double unused=0;Vec reference=measure(ref,0,unused);double rms=0;for(float v:reference){if(!std::isfinite(v))throw NumericError("Nonfinite FP16 GEMM result during kernel selection (input overflow)");rms+=double(v)*v;}rms=std::sqrt(rms/std::max<size_t>(1,reference.size()));
        const U reps=options.phoenixSelect>=3?7:options.phoenixSelect==2?5:3;
        auto check=[&](int cfg,const Vec& got,double& rel){
            if(cfg==ref){rel=0;return true;}
            double sq=0;for(size_t i=0;i<got.size();++i){if(!std::isfinite(got[i])){rel=INFINITY;return false;}double err=double(got[i])-reference[i];sq+=err*err;}
            rel=std::sqrt(sq/std::max<size_t>(1,got.size()))/std::max(rms,1e-12);
            return rel<=(Engine::v5Shape(U(cfg)).fold?5e-3:1e-5);
        };
        auto valid=[&](int cfg,double& rel){double ms;return check(cfg,measure(cfg,0,ms),rel);};
        int chosen=-1;std::string source;double rel=0;
        auto name=[](int cfg){return stem(Engine::v5Shape(U(cfg)).name);};
        if(phoenixForced>=0){
            if(valid(def,rel)){chosen=def;source="forced";}
            else{++phoenixRejected;std::cout<<"phoenix_rejected="<<name(def)<<" shape="<<m<<"x"<<n<<"x"<<k<<" rel_rms="<<rel<<" reason=forced_kernel_invalid\n";def=phoenixDefault(m,n,k);}
        }
        if(chosen<0){auto cached=phoenixCached.find(key);
            if(cached!=phoenixCached.end()){if(valid(cached->second,rel)){chosen=cached->second;source="cache";++phoenixCacheHits;}else{++phoenixCacheRejected;std::cout<<"phoenix_cache_rejected="<<name(cached->second)<<" rel_rms="<<rel<<"\n";}}}
        if(chosen<0&&options.phoenixSelect==0){if(valid(def,rel)){chosen=def;source="default";}else{++phoenixRejected;std::cout<<"phoenix_rejected="<<name(def)<<" rel_rms="<<rel<<" reason=default_invalid\n";}}
        const auto selectStart=std::chrono::steady_clock::now();
        if(chosen<0&&options.phoenixSelect>0&&phoenixSelectSeconds>=phoenixBudget()){
            if(!phoenixBudgetHit)std::cout<<"phoenix_select_budget_exhausted="<<phoenixBudget()<<"s remaining_shapes=validated_default\n";phoenixBudgetHit=true;
            if(valid(def,rel)){chosen=def;source="default_budget";}}
        if(chosen<0&&options.phoenixSelect>0){
            double best=INFINITY,defMs=INFINITY;int winner=-1;U tried=0,rejected=0;
            for(int cfg:phoenixCandidates(def)){
                // Finish a candidate atomically and keep at least one validated choice.
                double spent=std::chrono::duration<double>(std::chrono::steady_clock::now()-selectStart).count();
                if(winner>=0 && phoenixSelectSeconds+spent>=phoenixBudget())break;
                double ms=0;Vec got=measure(cfg,reps,ms);
                ++tried;if(!check(cfg,got,rel)){++rejected;++phoenixRejected;std::cout<<"phoenix_rejected="<<name(cfg)<<" shape="<<m<<"x"<<n<<"x"<<k<<" flags="<<flags<<" rel_rms="<<rel<<" reason=numerical\n";continue;}
                ++phoenixMeasured;if(cfg==def)defMs=ms;
                if(ms<best){best=ms;winner=cfg;}
            }
            if(winner>=0){chosen=(std::isfinite(defMs)&&best*1.03>=defMs)?def:winner;source="measured";
                std::cout<<"phoenix_select="<<m<<"x"<<n<<"x"<<k<<" flags="<<flags<<" precision="<<(options.f16Acc?"packed16":"mixed32")<<" kernel="<<name(chosen)<<" measured_ms="<<(chosen==def?defMs:best)<<" default="<<name(def)<<" default_ms="<<defMs<<" candidates="<<tried<<" rejected="<<rejected<<"\n";}
        }
        phoenixSelectSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-selectStart).count();
        if(chosen<0){chosen=ref;source="reference_fallback";std::cout<<"phoenix_all_rejected="<<m<<"x"<<n<<"x"<<k<<" kernel="<<name(ref)<<" precision=fp16_acc32\n";}
        phoenixSelected[key]=chosen;phoenixSource[key]=source;phoenixSelectSubmissions+=e.submissionCount()-submissionsBefore;e.begin();return chosen;
    }
    void mm(size_t a,size_t b,size_t c,U m,U n,U k,U flags=0,size_t bias=0,bool sync=true){
        size_t d=(flags&4)?bias:dummy;
        if(options.mixed){auto pa=packed(a,halfA,m*k),pb=packed(b,halfB,k*n);
            // Mixed precision always synchronizes: the packed scratch buffers are shared.
            if(v42&&v5Loaded&&Engine::v3Aligned(m,n,k,flags)){
                int cfg=phoenixChoose(m,n,k,flags,pa,pb,c,d);auto& sh=Engine::v5Shape(U(cfg));
                e.v5HalfGemm(pa,pb,c,d,m,n,k,flags,U(cfg));e.barrier();++v5Calls;
                reportKernel(m,n,k,flags,sh.fold?"fp16_acc16":"fp16_acc32",stem(sh.name)+(sh.fold?"_fold"+std::to_string(sh.fold):""),phoenixSource[{m,n,k,flags}].c_str());return;
            }
            if(v31Matrix&&m%32==0&&n%32==0&&k%16==0&&Engine::v3Aligned(m,n,k,flags)){
                e.dispatch(170,{pa,pb,(flags&4)?matrixScratch:c,dummy},{m,n,k,flags&3},n/32,m/32);e.barrier();
                if(flags&4)op(24,matrixScratch,bias,c,dummy,m,n,0,e.v2Groups(uint64_t(m)*n));
                ++matrixCalls;reportKernel(m,n,k,flags,"fp16_matrix","v31_matrix_w"+std::to_string(v31MatrixWave),"matrix_auto");return;
            }
            if(v31Half&&Engine::v3Aligned(m,n,k,flags)){
                if(auto* x=profileFor(m,n,k,flags,true))
                    if(validateProfile(*x,pa,pb,c,d,[&]{e.dispatch(136,{pa,pb,c,d},{m,n,k,flags},(n+31)/32,(m+31)/32);})){
                        emitProfile(*x,pa,pb,c,d);e.barrier();++profileCalls;reportKernel(m,n,k,flags,"fp16_profile","variant_"+std::to_string(x->bm)+"x"+std::to_string(x->bn),"profile");return;}
                U cfg=halfKernel(m,n,k);auto sh=Engine::halfShape(cfg);
                e.v31HalfGemm(pa,pb,c,d,m,n,k,flags,cfg);e.barrier();++v31HalfCalls;
                reportKernel(m,n,k,flags,sh.f16acc?"fp16_acc16":"fp16_acc32","v31_f16_"+std::to_string(sh.bm)+"x"+std::to_string(sh.bn),"default");return;
            }
            if(matrixActive&&m%16==0&&n%16==0&&k%16==0){
                e.matrixGemm(pa,pb,(flags&4)?matrixScratch:c,m,n,k,flags&3);e.barrier();
                if(flags&4)op(24,matrixScratch,bias,c,dummy,m,n,0,e.v2Groups(uint64_t(m)*n));
                ++matrixCalls;
            }else{if(matrixActive)++matrixFallbacks;e.dispatch(nativeHalfActive?140u:136u,{pa,pb,c,d},{m,n,k,flags},(n+31)/32,(m+31)/32);e.barrier();}
            return;
        }
        auto emit=[&](int id){
            if(id<2)e.v2Gemm(a,b,c,d,m,n,k,flags,id==1);
            else if(id==100)e.dispatch(138,{a,b,c,d},{m,n,k,flags},(n+31)/32,(m+63)/64);
            else if(id==101||id==102)e.dispatch(id==101?144:145,{a,b,c,d},{m,n,k,flags},(n+63)/64,id==101?(m+31)/32:(m+63)/64);
            else if(id==103)e.dispatch(149,{a,b,c,d},{m,n,k,flags},(n+63)/64,(m+31)/32);
            else if(id>=200&&id<200+int(Engine::kV3Configs)){e.v3Gemm(a,b,c,d,m,n,k,flags,U(id-200),v3ScratchBuf);++v3Calls;}
            else if(id==104){req(uint64_t(m)*n<=splitElements,"Split-K scratch range");e.dispatch(150,{a,b,splitScratch,dummy},{m,n,k,flags&3},(n+63)/64,4*((m+31)/32));e.barrier();e.dispatch(151,{splitScratch,dummy,c,d},{m,n,0,flags},e.v2Groups(uint64_t(m)*n));}
            else e.apexGemm(a,b,c,d,m,n,k,(flags&4)?2u:0u,U(id-2),0);
        };
        std::array<U,4> key{m,n,k,flags};
        if(auto* x=profileFor(m,n,k,flags,false))
            if(validateProfile(*x,a,b,c,d,[&]{emit(0);})){
                if(pendingUnsynced&&x->split>1){e.barrier();pendingUnsynced=false;}
                emitProfile(*x,a,b,c,d);++profileCalls;reportKernel(m,n,k,flags,"fp32","variant_"+std::to_string(x->bm)+"x"+std::to_string(x->bn)+(x->split>1?"_s"+std::to_string(x->split):""),"profile");
                if(sync||x->split>1){e.barrier();pendingUnsynced=false;}else{++barriersElided;pendingUnsynced=true;}
                return;
            }
        if(options.autotune&&selected.find(key)==selected.end()){
            req(!tuningWarm,"Unexpected GEMM shape after tuning warmup");
            // Finish preceding dependencies before timing candidates on live input.
            e.submit();
            std::vector<int> ids{0,1};
            if(options.fastPath&&n%4==0&&((flags&1)?m%4==0:k%4==0)&&((flags&2)?k%4==0:true)){ids.push_back(100);if(v22Gemm){ids.push_back(101);ids.push_back(102);if(v22Ping)ids.push_back(103);if(splitScratch&&k>=64&&uint64_t(m)*n<=splitElements)ids.push_back(104);}}
            if(!(flags&3)&&n%4==0&&k%4==0)for(U id:options.rdna4?std::vector<U>{0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34}:std::vector<U>{0,8,16,18,26,34})
                if(e.loadApex(shaderDir,id,0))ids.push_back(int(id)+2);
            for(int id:v3Candidates(m,n,k,flags))ids.push_back(id);
            Vec reference;double best=std::numeric_limits<double>::infinity();int winner=0;
            auto validAgainst=[&](const Vec& data){if(data.size()!=reference.size())return false;for(size_t j=0;j<data.size();++j)if(!std::isfinite(data[j])||!std::isfinite(reference[j])||std::abs(data[j]-reference[j])>.002f+.001f*std::abs(reference[j]))return false;return true;};
            auto cached=cachedWinners.find(key);
            if(cached!=cachedWinners.end()&&std::find(ids.begin(),ids.end(),cached->second)!=ids.end()){
                e.begin();emit(0);e.barrier();e.submit();reference=e.download(c);
                e.begin();emit(cached->second);e.barrier();e.submit();auto data=e.download(c);
                if(validAgainst(data)){selected[key]=cached->second;std::cout<<"runtime_tune_cache_hit="<<m<<"x"<<n<<"x"<<k<<" flags="<<flags<<" candidate="<<cached->second<<std::endl;e.begin();emit(cached->second);e.barrier();return;}
                std::cout<<"runtime_tune_cache_rejected=1\n";
            }
            for(int id:ids){
                std::vector<double> times;
                for(int rep=0;rep<3;++rep){e.begin();e.startTime();emit(id);e.endTime();e.barrier();auto t=e.submit(true);if(rep)times.push_back(t[1]>0?t[1]:t[0]);}
                auto data=e.download(c);bool valid=true;
                if(id==0){reference=data;for(float x:reference)req(std::isfinite(x),"Tuning reference nonfinite");}
                else for(size_t j=0;j<data.size();++j)if(!std::isfinite(data[j])||std::abs(data[j]-reference[j])>.002f+.001f*std::abs(reference[j])){valid=false;break;}
                double time=median(times);if(valid&&time>0&&time<best/1.03){best=time;winner=id;}
            }
            selected[key]=winner;std::cout<<"runtime_tune="<<m<<"x"<<n<<"x"<<k<<" flags="<<flags<<" candidate="<<winner<<" measured_ms="<<best<<std::endl;
            e.begin();
        }
        int chosen=options.autotune?selected.at(key):defaultKernel(m,n,k,flags);
        // Kernels that share a scratch buffer must not overlap an unsynchronized predecessor.
        bool scratch=chosen==104||chosen==205||chosen==206;
        if(pendingUnsynced&&scratch){e.barrier();pendingUnsynced=false;}
        emit(chosen);reportKernel(m,n,k,flags,"fp32",kernelName(chosen),options.autotune?"tuned":"default");
        // Apex V3.1 barrier elision: independent GEMMs (Q/K/V projections, weight gradients)
        // skip the full barrier; the next barrier orders them for every later reader or writer.
        if(sync||!options.apexV31||scratch){e.barrier();pendingUnsynced=false;}else{++barriersElided;pendingUnsynced=true;}
    }
    void norm(size_t a,size_t n,size_t out,size_t gamma,size_t beta){
        e.neural(a,a,n,R,D,1);e.barrier();op(0,n,w(gamma),out,w(beta),R,D,0,R);
    }
    void normBack(size_t a,size_t n,size_t grad,size_t out,size_t gamma,size_t beta){
        if(options.v22){e.dispatch(142,{n,grad,g(gamma),g(beta)},{R,D,0,0},(D+15)/16);computeBarrier();}
        else{op(2,n,grad,g(gamma),dummy,R,D,0,(D+63)/64);
        e.training(grad,dummy,g(beta),dummy,R,D,0,3);e.barrier();}
        op(1,a,grad,out,w(gamma),R,D,0,R);
    }
    void add(size_t a,size_t b,size_t c,U rows,U width){e.neural(a,b,c,rows,width,3);e.barrier();}
    void copy(size_t a,size_t b){e.copy(a,b,e.v2BufferBytes(b));e.barrier();}
    void mask(size_t a,size_t c,U count,U s){
        if(options.deepV22){op(25,a,stepControl,c,dummy,count,0,s,e.v2Groups(count));return;}
        if(drop==0){copy(a,c);return;}
        U bits;std::memcpy(&bits,&drop,4);
        op(5,a,dummy,c,dummy,count,bits,s,std::min<U>(4096,(count+63)/64));
    }
    void residual(size_t input,size_t skip,size_t out,U count,U s){
        if(options.deepV22){op(26,input,skip,out,stepControl,count,0,s,e.v2Groups(count));return;}
        U bits;std::memcpy(&bits,&drop,4);
        op(22,input,skip,out,dummy,count,bits,s,e.v2Groups(count));
    }
    U normGroups(const Param& p)const{return std::min<U>(128,(p.count+255)/256);}
    bool batchLayers()const{return options.fastPath&&(!options.autotune||tuningWarm)&&!options.recompute;}
    U key(U step,U layer,U kind){return seed^(options.deepV22?0u:(step+1)*0x9e3779b9u)^((layer+1)*0x85ebca6bu)^((kind+1)*0xc2b2ae35u);}
    void att(U mode,size_t a,size_t b,size_t c){
        if(options.deepV22&&(mode==2||mode==4||mode==6||mode==7))e.dispatch(148,{a,b,c,a},{B,T,D,(A<<16)|mode},(D/A+7)/8,((T+7)/8)*B*A);
        else e.v2Attention(a,b,c,B,T,D,A,mode,options.fastPath);computeBarrier();
    }
    void attentionForward(Layer& x,U s){
        if(options.deepV22){e.dispatch(146,{scores,stepControl,x.P,x.PD},{T,D/A,s,0},B*A*T);computeBarrier();}
        else{att(1,scores,dummy,x.P);mask(x.P,x.PD,P,s);}
    }
    void attentionBackward(Layer& x,U s){
        if(options.deepV22){e.dispatch(146,{x.P,ddp,ds,stepControl},{T,D/A,s,1},B*A*T);computeBarrier();}
        else{mask(ddp,dp,P,s);att(5,x.P,dp,ds);}
    }
    void init(const std::filesystem::path& dir,U device,U b,U t,U d,U heads,U layersN,U vocab,float dropout,float rate){
        if(options.zeroAdam)cpu.reset(new zero::Optimizer(options.zeroThreads,options.zeroVector));
        shaderDir=dir;lossScale=options.dynamicScale?float(options.scaleInit):1.f;B=b;T=t;D=d;A=heads;L=layersN;V=vocab;R=B*T;H=4*D;P=B*A*T*T;drop=dropout;lr=baseLR=rate;
        req(B&&T&&D&&A&&L&&V&&D%A==0&&R<=1024&&V>=2&&drop>=0&&drop<.5&&lr>0&&lr<=.1,"Invalid native shape/config");
        U largest=std::max({V*D,H*D,R*V,R*H,P});
        if(options.matrixAuto){
            // Startup measurement on this model's main GEMM shapes; kept only if correct and faster.
            auto probe=probeCooperativeMatrix(dir,device,{{R,D,D,2},{R,H,D,6},{R,D,H,6},{D,D,R,1}});
            v31MatrixWave=probe.wave;std::cout<<"matrix_auto="<<(probe.wave?"enabled":"disabled")<<" matrix_wave="<<probe.wave<<" matrix_probe_ms="<<probe.matrixMs<<" fp16_probe_ms="<<probe.halfMs<<(probe.reason.empty()?"":" reason=\""+probe.reason+"\"")<<std::endl;
        }
        if(!options.profile.empty())e.allowVariantSubgroups();
        v42=options.v42!=0;const bool phoenixHalfGraph=v42&&options.mixed&&options.phoenixGraph&&options.accumulation==1;
        e.setPhoenixArch(options.phoenixArch);
        e.setPipelineCachePath(options.cache);e.init(device,dir,std::max<uint64_t>(uint64_t(largest)*8,8192),true,options.matrix?options.matrixWave:v31MatrixWave,options.matrix||v31MatrixWave,0,16,options.fastPath,options.graphReplay||phoenixHalfGraph,options.deepV22);
        if(v42){
            const auto& pr=e.phoenixArch();
            if(!options.budget){uint64_t mib=pr.budgetMiB?pr.budgetMiB:uint64_t(double(e.localHeapBytes())*0.85)>>20;if(mib)options.budget=mib<<20;}
            if(options.mixed&&!e.hasNativeHalf()){std::cout<<"phoenix_fp16=unavailable reason=shaderFloat16_not_exposed\n";precisionFallback("capability_shaderFloat16");}
            std::cout<<"v42_target="<<pr.key<<" v42_budget_mib="<<(options.budget>>20)<<" v42_checkpoint="<<(options.checkpointV3?"v3":"standard")<<" v42_phoenix_select="<<options.phoenixSelect<<" v42_phoenix_graph="<<(options.mixed&&phoenixHalfGraph)<<std::endl;
        }
        if(options.v4){
            // Keep the 1 GiB snapshot cap. Use streaming writes for larger models.
            const uint64_t params=uint64_t(D)*(V+T+2ull+uint64_t(L)*(12ull*D+13));
            if(params>uint64_t(1<<30)/12)options.asyncCheckpoint=false;
            std::cout<<"v41_target="<<(e.isNavi21XT()?"n21":"portable")
                     <<" v41_async="<<options.asyncCheckpoint<<std::endl;
        }
        if(options.rdna4)req(e.isRDNA4Target(),"RDNA4 RX 9070 XT profile requires the matching AMD adapter");
        std::cout<<"rdna4_profile="<<options.rdna4<<" local_heap_bytes="<<e.localHeapBytes()<<"\n";
        e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,133,"apex_v2_ops.spv");e.loadExtra(dir,134,"apex_v2_attention.spv");e.loadExtra(dir,135,"apex_v2_vector.spv");if(options.fastPath){e.loadExtra(dir,137,"apex_v21_attention.spv");e.loadExtra(dir,138,"apex_v21_gemm64.spv");e.loadExtra(dir,141,"apex_v21_attention_value.spv");}if(options.mixed){e.loadExtra(dir,136,"apex_v2_half.spv");if(options.nativeHalf&&e.hasNativeHalf()){e.loadExtra(dir,140,"apex_v21_native_half.spv");nativeHalfActive=true;}}if(options.fusedQkv)e.loadExtra(dir,139,"apex_v21_qkv_split.spv");
        std::cout<<"native_half_active="<<nativeHalfActive<<" fused_qkv="<<options.fusedQkv<<"\n";
        if(options.budget)e.setAllocationLimit(options.budget);e.setArena(options.pooled);e.setDescriptorReuse(true);dummy=tensor(1);e.upload(dummy,Vec{0});if(options.mixed){halfA=tensor((size_t(largest)+1)/2);halfB=tensor((size_t(largest)+1)/2);}
        if(options.matrix){e.loadMatrix(dir,options.matrixWave);matrixSelfTest();matrixScratch=tensor(largest);matrixActive=true;}
        std::cout<<"matrix_active="<<matrixActive<<" matrix_wave="<<(matrixActive?options.matrixWave:0)<<"\n";
        if(options.v22){e.loadExtra(dir,142,"apex_v22_norm_grad.spv");e.loadExtra(dir,143,"apex_v22_qkv_join.spv");v22Gemm=e.supportsV22Gemm();if(v22Gemm){e.loadExtra(dir,144,"apex_v22_gemm32x64.spv");e.loadExtra(dir,145,"apex_v22_gemm64x64.spv");}}
        if(options.deepV22){e.loadExtra(dir,146,"apex_v22_softmax_dropout.spv");e.loadExtra(dir,147,"apex_v22_bias_grad.spv");e.loadExtra(dir,148,"apex_v22_attention_value.spv");stepControl=tensor(2);e.upload(stepControl,Vec{0,drop});}
        if(options.deepV22&&options.autotune&&v22Gemm){v22Ping=e.supportsV22Ping();if(v22Ping)e.loadExtra(dir,149,"apex_v22_gemm_ping.spv");splitElements=U(std::min<uint64_t>({uint64_t(largest),1048576ull,e.maxStorageBytes()/16}));if(splitElements){splitScratch=tensor(size_t(splitElements)*4);e.loadExtra(dir,150,"apex_v22_gemm_split.spv");e.loadExtra(dir,151,"apex_v22_split_reduce.spv");}}
        if(options.apexV31&&options.mixed){
            v31Half=e.loadV31Half(dir)>0;e.loadExtra(dir,136,"apex_v2_half.spv");
            if(v31MatrixWave){v31Matrix=e.loadVariant(dir/("apex_v31_matrix_w"+std::to_string(v31MatrixWave)+".spv"),170,v31MatrixWave);if(v31Matrix&&!matrixScratch)matrixScratch=tensor(largest);}
            std::cout<<"apex_v31_fp16="<<v31Half<<" f16_accumulate="<<options.f16Acc<<" v31_matrix="<<v31Matrix<<"\n";
            if(v42){
                v5Loaded=e.loadV5Half(options.v6?dir/"v6":dir,options.phoenixExperimental||options.phoenixSelect>=3,options.v6);
                if(options.v6)req(v5Loaded>0,"No launchable V6 shader; rebuild or use gemm_v6=0");
                if(!options.phoenixKernel.empty()){phoenixForced=Engine::v5Find(options.phoenixKernel+".spv");
                    req(phoenixForced>=0&&e.hasV5(U(phoenixForced))&&(Engine::v5Shape(U(phoenixForced)).fold>0)==options.f16Acc,"phoenix_kernel must name a loaded V5 kernel of the active accumulation precision");}
                std::cout<<"phoenix_v5_loaded="<<v5Loaded<<" phoenix_v5_table="<<Engine::kV5Configs<<" phoenix_forced="<<(phoenixForced>=0?stem(Engine::v5Shape(U(phoenixForced)).name):std::string("none"))<<"\n";
                if(!v5Loaded)precisionFallback("no_phoenix_v5_kernels");
            }
        }
        if(options.apexV3||options.apexV31){
            v3Count=e.loadV3(dir);v3Active=v3Count>0;
            if(v3Active){v3ScratchElements=std::min<uint64_t>(uint64_t(largest)*4,uint64_t(4)*1048576);v3ScratchElements=std::min<uint64_t>(v3ScratchElements,e.maxStorageBytes()/4);v3ScratchBuf=tensor(size_t(v3ScratchElements));}
            std::cout<<"apex_v3_active="<<v3Active<<" v3_configurations="<<v3Count<<" v3_scratch_elements="<<v3ScratchElements<<"\n";
        }
        if(options.wholeStep){
            req(e.supportsControlBuffer(),"Whole-step graph requires five storage-buffer bindings");
            optControl=tensor(8);e.upload(optControl,Vec(8,0.f));e.setControlBuffer(optControl);e.loadExtra(dir,160,"apex_v3_optimizer.spv");
        }
        if(phoenixHalfGraph&&options.mixed){
            if(!e.supportsControlBuffer()){std::cout<<"phoenix_graph=unavailable reason=control_binding\n";}
            else{optControl=tensor(16);e.upload(optControl,Vec(16,0.f));hostCtl=tensor(4);e.upload(hostCtl,Vec(4,0.f));readback=e.hostBuffer(VkDeviceSize(R+16)*4,true);
                e.setControlBuffer(optControl);e.loadExtra(dir,199,"phoenix_step.spv");phoenixGraphActive=true;}
            std::cout<<"phoenix_graph="<<phoenixGraphActive<<"\n";
        }
        loadWinners();loadProfile();phoenixLoadCache();
        if(options.fusedQkv||options.v22){qkvWeight=tensor(size_t(3)*D*D);qkvOutput=tensor(size_t(3)*R*D);}
        emb=weight("token_emb.weight",V*D);pos=weight("pos_emb.weight",T*D);
        for(U i=0;i<L;++i){
            std::string n="blocks."+std::to_string(i)+".";Layer x{};
            x.g1=weight(n+"ln1.weight",D,true);x.bn1=weight(n+"ln1.bias",D,false,true);
            x.q=weight(n+"attn.query.weight",D*D);x.k=weight(n+"attn.key.weight",D*D);x.v=weight(n+"attn.value.weight",D*D);
            x.proj=weight(n+"attn.proj.weight",D*D);x.pb=weight(n+"attn.proj.bias",D,false,true);
            x.g2=weight(n+"ln2.weight",D,true);x.bn2=weight(n+"ln2.bias",D,false,true);
            x.w1=weight(n+"mlp.0.weight",H*D);x.b1=weight(n+"mlp.0.bias",H,false,true);
            x.w2=weight(n+"mlp.2.weight",D*H);x.b2=weight(n+"mlp.2.bias",D,false,true);
            if(options.deepV22&&!options.recompute&&i>0){x.x=layers.back().out;++activationAliases;}else x.x=tensor(R*D);
            if(options.recompute&&i>0){
                const auto& a=layers[0];x.n1=a.n1;x.a1=a.a1;x.Q=a.Q;x.K=a.K;x.V=a.V;x.P=a.P;x.PD=a.PD;x.C=a.C;x.R=a.R;x.n2=a.n2;x.a2=a.a2;x.Z=a.Z;x.H=a.H;x.out=a.out;
            }else{
                x.n1=tensor(R*D);x.a1=tensor(R*D);x.Q=tensor(R*D);x.K=tensor(R*D);x.V=tensor(R*D);
                if(options.replayAttention&&i){
                    x.P=layers[0].P;x.PD=layers[0].PD;activationAliases+=2;
                }else{x.P=tensor(P);x.PD=tensor(P);}
                x.C=tensor(R*D);x.R=tensor(R*D);x.n2=tensor(R*D);x.a2=tensor(R*D);
                x.Z=tensor(R*H);x.H=tensor(R*H);x.out=tensor(R*D);
            }layers.push_back(x);
        }
        fg=weight("ln_f.weight",D,true);fb=weight("ln_f.bias",D,false,true);
        X=tensor(R*D);N=tensor(R*D);F=tensor(R*D);logits=tensor(R*V);losses=tensor(R);tokens=tensor(R);targets=tensor(R);
        scores=tensor(P);tmp=tensor(R*D);project=tensor(R*D);ff=tensor(R*D);
        dx0=tensor(R*D);dx1=tensor(R*D);dy=tensor(R*V);dz=tensor(R*H);dh=tensor(R*H);dn=tensor(R*D);dr=tensor(R*D);
        go=tensor(R*D);dc=tensor(R*D);dq=tensor(R*D);dk=tensor(R*D);dv=tensor(R*D);
        dp=options.deepV22?dummy:tensor(P);ddp=tensor(P);ds=tensor(P);s1=options.v22?dummy:tensor(R*D);s2=options.v22?dummy:tensor(R*D);
        dhead=tensor(V*D);dembed=options.deepV22?dummy:tensor(V*D);
        for(const auto& p:params)normPartialCount+=normGroups(p);
        norms=tensor(options.fastPath?normPartialCount:params.size());clip=tensor(1);scaled=options.fastPath?dummy:tensor(size_t(largest)+4);
        if(!cpu){e.begin();for(auto& p:params)e.zero(p.state);e.barrier();e.submit();}
        else std::cout<<"zero_backend="<<cpu->backend()<<" zero_threads="<<options.zeroThreads<<" fabric_host_state_bytes="<<hostStateBytes<<"\n";
        uint64_t count=0;for(auto& p:params)count+=p.count;
        std::cout<<"native_v2=1 parameters="<<count<<" layers="<<L<<" heads="<<A<<" width="<<D<<" batch="<<B<<" context="<<T<<" vocab="<<V<<" dropout="<<drop<<"\n";
    }
    void batch(const Vec& x,const Vec& y){
        req(x.size()==R&&y.size()==R,"Batch shape");
        for(auto* a:{&x,&y})for(float v:*a)req(std::isfinite(v)&&v>=0&&v<V&&v==std::floor(v),"Invalid token");
        if(options.deepV22)e.uploadSmallAsync({{tokens,&x},{targets,&y}});else if(options.fastPath)e.uploadPair(tokens,x,targets,y);else{e.upload(tokens,x);e.upload(targets,y);}
    }
    void forwardBlock(U step,U i,bool propagate,bool own=true){
            auto& x=layers[i];if(own)e.begin();norm(x.x,x.n1,x.a1,x.g1,x.bn1);
            if(options.fusedQkv){
                uint64_t bytes=uint64_t(D)*D*4;
                e.copyAt(w(x.q),qkvWeight,bytes,0);e.copyAt(w(x.k),qkvWeight,bytes,bytes);e.copyAt(w(x.v),qkvWeight,bytes,2*bytes);e.barrier();
                mm(x.a1,qkvWeight,qkvOutput,R,3*D,D,2);
                e.dispatch(139,{qkvOutput,x.Q,x.K,x.V},{R,D,0,0},e.v2Groups(uint64_t(R)*D));e.barrier();
            }else{mm(x.a1,w(x.q),x.Q,R,D,D,2,0,false);mm(x.a1,w(x.k),x.K,R,D,D,2,0,false);mm(x.a1,w(x.v),x.V,R,D,D,2);}
            att(0,x.Q,x.K,scores);attentionForward(x,key(step,i,1));att(2,x.PD,x.V,x.C);
            mm(x.C,w(x.proj),project,R,D,D,6,w(x.pb));
            if(options.fastPath)residual(project,x.x,x.R,R*D,key(step,i,2));
            else{mask(project,tmp,R*D,key(step,i,2));add(x.x,tmp,x.R,R,D);}
            norm(x.R,x.n2,x.a2,x.g2,x.bn2);mm(x.a2,w(x.w1),x.Z,R,H,D,6,w(x.b1));
            op(3,x.Z,dummy,x.H,dummy,R,H,0,R);mm(x.H,w(x.w2),ff,R,D,H,6,w(x.b2));
            if(options.fastPath)residual(ff,x.R,x.out,R*D,key(step,i,3));
            else{mask(ff,tmp,R*D,key(step,i,3));add(x.R,tmp,x.out,R,D);}
        if(propagate&&i+1<L&&x.out!=layers[i+1].x)copy(x.out,layers[i+1].x);if(own)e.submit();
    }
    bool needsWarm()const{return options.autotune||profileLoaded||(v42&&options.mixed);}
    bool graphReady()const{return options.graphReplay&&(!needsWarm()||tuningWarm);}
    bool fusedReady()const{return options.wholeStep&&(!needsWarm()||tuningWarm);}
    bool phoenixReady()const{return phoenixGraphActive&&options.mixed&&tuningWarm;}
    // Graph identity: master-weight parity (weights alternate between two buffers) and kind.
    uint64_t graphKey(U kind)const{return (uint64_t(params.at(emb).w)<<2)|kind;}
    // Norm partials, GPU clip coefficient and AdamW for every parameter, recorded into
    // the current command buffer. The coefficient poisons itself on any nonfinite loss
    // or norm, and AdamW then leaves weights and moments unchanged.
    void optimizerBody(){
        U offset=0,one=0;float unit=1.f;std::memcpy(&one,&unit,4);
        for(const auto& p:params){U groups=normGroups(p);e.dispatch(133,{p.g,dummy,norms,dummy},{p.count,one,offset,20u},groups);offset+=groups;}
        computeBarrier();req(offset==normPartialCount,"Gradient partial count mismatch");
        e.dispatch(160,{norms,losses,clip,dummy},{normPartialCount,R,0,1u},1);computeBarrier();
        for(const auto& p:params)e.dispatch(160,{p.w,p.g,p.next,p.state},{p.count,0,0,2u},e.v2Groups(p.count));
        computeBarrier();
    }
    // One submission per training step: forward, backward and optimizer, then one readback
    // of the per-row losses and clip coefficient. Returns the mean loss.
    double fusedStep(U serial,U step){
        lr=scheduled(step);Vec control{lr,options.decay,float(step),options.clip,0,0,0,0};
        e.uploadSmallAsync({{optControl,&control}});
        Vec stepCtl{float(serial),drop};e.uploadSmallAsync({{stepControl,&stepCtl}});
        auto body=[&]{forwardBody(serial,true);backwardBody(serial,true);optimizerBody();};
        if(options.graphReplay)e.runGraph(graphKey(2),body);else{e.begin();body();e.submit();}
        double sum=0;float coef=0;bool finite=true;U part=0;
        e.downloadSequenceBytes({losses,optControl},[&](const void* bytes,size_t n){
            if(part++==0){req(n==size_t(R)*4,"Loss readback size");Vec v(R);std::memcpy(v.data(),bytes,n);for(float x:v){if(!std::isfinite(x))finite=false;sum+=x;}}
            else{req(n==32,"Control readback size");std::memcpy(&coef,static_cast<const char*>(bytes)+16,4);}});
        if(!finite)throw NumericError("Nonfinite loss");
        if(!std::isfinite(coef)||coef<=0)throw NumericError("Nonfinite gradient norm");
        for(auto& p:params)std::swap(p.w,p.next);
        packedValid.clear();++fusedSteps;return sum/R;
    }
    // Apex V4.2 Phoenix Graph V2 optimizer: unscaled norm partials, GPU finite check and loss
    // scale update, then AdamW that leaves weights and moments unchanged on a skipped step.
    void phoenixOptimizer(){
        U offset=0;
        for(const auto& p:params){U groups=normGroups(p);e.dispatch(199,{p.g,dummy,norms,dummy},{p.count,0,offset,2u},groups);offset+=groups;}
        computeBarrier();req(offset==normPartialCount,"Gradient partial count mismatch");
        e.dispatch(199,{norms,losses,clip,dummy},{normPartialCount,R,0,3u},1);computeBarrier();
        for(const auto& p:params)e.dispatch(199,{p.w,p.g,p.next,p.state},{p.count,0,0,4u},e.v2Groups(p.count));
        computeBarrier();
    }
    // One graph replay per step and no readback submission: the graph copies the per-row
    // losses and the control block into a persistent host-visible buffer.
    double phoenixStep(U serial,U step){
        if(!phoenixStateReady){Vec init(16,0.f);init[8]=lossScale;init[9]=float(scaleGood);init[13]=float(options.scaleInterval);init[14]=float(options.scaleMax);e.upload(optControl,init);phoenixStateReady=true;}
        lr=scheduled(step);Vec hc{lr,options.decay,float(step),options.clip};
        Vec stepCtl{float(serial),drop};
        if(!batchX.empty()){
            e.uploadSmallAsync({{hostCtl,&hc},{stepControl,&stepCtl},{tokens,&batchX},{targets,&batchY}});
            batchX.clear();batchY.clear();++groupedInputs;
        }else e.uploadSmallAsync({{hostCtl,&hc},{stepControl,&stepCtl}});
        auto body=[&]{e.copyAt(hostCtl,optControl,16,0);e.barrier();packedValid.clear();forwardBody(serial,true);backwardBody(serial,true);phoenixOptimizer();
            e.copyToHost(losses,readback,0);e.copyToHost(optControl,readback,VkDeviceSize(R)*4);};
        e.runGraph(graphKey(3),body);
        const float* out=static_cast<const float*>(e.mapped(readback));
        double sum=0;bool finite=true;for(U i=0;i<R;++i){if(!std::isfinite(out[i]))finite=false;sum+=out[i];}
        const float* ctl=out+R;float prevScale=lossScale;lossScale=ctl[8];scaleGood=U(ctl[9]);U status=U(ctl[12]);
        for(auto& p:params)std::swap(p.w,p.next);
        packedValid.clear();++fusedSteps;
        if(status){++overflowSkips;std::cout<<"loss_scale_skip="<<lossScale<<" status="<<(status==2?"nonfinite_loss":"gradient_overflow")<<" consecutive="<<ctl[11]<<std::endl;
            if(prevScale<=1.f&&ctl[11]>=4.f)throw NumericError(status==2?"Persistent nonfinite loss at loss scale 1":"Persistent gradient overflow at loss scale 1");}
        else if(lossScale>prevScale)std::cout<<"loss_scale_grow="<<lossScale<<"\n";
        return finite?sum/R:std::numeric_limits<double>::quiet_NaN();
    }
    // Explicit, logged FP32 fallback (never silent): graphs recorded for half precision are discarded.
    void precisionFallback(const std::string& reason){
        options.mixed=false;nativeHalfActive=false;matrixActive=false;lossScale=1;scaleGood=0;++precisionFallbacks;fallbackReason=reason;
        if(phoenixGraphActive){phoenixGraphActive=false;e.clearGraphs();}
        std::cout<<"precision_fallback=fp32 reason="<<reason<<std::endl;
    }
    void pumpCheckpoint(bool wait){if(ckpt&&ckpt->busy()&&ckpt->pump(wait)&&!checkpointBase.empty())ckpt->retain(checkpointBase,options.checkpointKeep);}
    std::filesystem::path checkpointBase;
    void checkpointV3(const std::filesystem::path& path,U step,uint64_t dataKey,bool blocking){
        std::vector<CheckpointStreamV3::Source> sources;for(auto& p:params){sources.push_back({p.w,e.bufferBytes(p.w)});sources.push_back({p.state,e.bufferBytes(p.state)});}
        if(!ckpt){
            VkDeviceSize payload=0;
            for(const auto& src:sources)payload+=src.bytes;
            const auto chunk=std::min(payload,VkDeviceSize(options.checkpointChunkMiB)<<20);
            ckpt.reset(new CheckpointStreamV3(e,chunk,options.checkpointCached));
        }
        if(ckpt->busy()){ckpt->finish();if(!checkpointBase.empty())ckpt->retain(checkpointBase,options.checkpointKeep);}
        U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&baseLR,4);
        std::array<U,12> header{0x32435442u,options.dynamicScale?2u:1u,B,T,D,A,L,V,db,lb,step,U(params.size())};
        std::string prefix(reinterpret_cast<const char*>(header.data()),header.size()*4);prefix.append(reinterpret_cast<const char*>(&dataKey),8);
        std::string suffix;if(options.dynamicScale){auto trailer=scaleTrailer();suffix.assign(reinterpret_cast<const char*>(trailer.data()),trailer.size()*4);}
        bool device=false;
        if(options.checkpointSnapshot!="host"&&!blocking){device=ckpt->reserveDevice(sources,VkDeviceSize(256)<<20);
            if(!device&&options.checkpointSnapshot=="device")std::cout<<"checkpoint_v3_device_snapshot=unavailable using=host_stream\n";}
        ckpt->begin(path,sources,prefix,suffix,device);
        if(!ckpt->deviceMode()||blocking){ckpt->finish();if(!checkpointBase.empty())ckpt->retain(checkpointBase,options.checkpointKeep);}
    }
    void forward(U step){
        if(options.deepV22){Vec control{float(step),drop};e.uploadSmallAsync({{stepControl,&control}});}
        if(graphReady()){e.runGraph(graphKey(0),[&]{forwardBody(step,true);});return;}
        forwardBody(step,false);
    }
    void forwardBody(U step,bool graph){
        if(!graph)e.begin();op(7,w(emb),tokens,X,w(pos),R,D,T,R);mask(X,layers[0].x,R*D,key(step,L,0));if(!graph)e.submit();
        if(graph){for(U i=0;i<L;++i)forwardBlock(step,i,true,false);}
        else if(batchLayers()){
            // Bound recording to three layers; each uses fewer than 64 descriptor sets.
            for(U first=0;first<L;first+=3){e.begin();for(U i=first;i<std::min(L,first+3);++i)forwardBlock(step,i,true,false);e.submit();}
        }else for(U i=0;i<L;++i)forwardBlock(step,i,true);
        if(!graph)e.begin();norm(layers.back().out,N,F,fg,fb);mm(F,w(emb),logits,R,V,D,2);
        U scaleBits=0;std::memcpy(&scaleBits,&lossScale,4);
        if(graph&&phoenixGraphActive&&options.mixed){e.dispatch(199,{logits,targets,dy,losses},{R,V,0,1},R);computeBarrier();}
        else op(options.dynamicScale&&options.mixed?28:6,logits,targets,dy,losses,R,V,scaleBits,R);
        if(!graph)e.submit();
    }
    void biasGrad(size_t grad,size_t param,U width){if(options.deepV22){e.dispatch(147,{grad,dummy,g(param),dummy},{R,width,0,0},(width+15)/16);computeBarrier();}else{e.training(grad,dummy,g(param),dummy,R,width,0,3);e.barrier();}}
    void backward(U step){
        if(graphReady())e.runGraph(graphKey(1),[&]{backwardBody(step,true);});else backwardBody(step,false);
        if(options.v22)qkvBackwardCalls+=L;
    }
    void backwardBody(U step,bool graph){
        if(!graph)e.begin();mm(dy,F,dhead,V,D,R,1,0,false);mm(dy,w(emb),dn,R,D,V);
        normBack(layers.back().out,N,dn,dx0,fg,fb);if(!graph)e.submit();
        size_t upstream=dx0,downstream=dx1;
        for(U j=L;j>0;--j){
            U i=j-1;if(options.recompute)forwardBlock(step,i,false);auto& x=layers[i];
            if(!graph&&(!batchLayers()||(L-j)%3==0))e.begin();
            mask(upstream,go,R*D,key(step,i,3));mm(go,x.H,g(x.w2),D,H,R,1,0,false);biasGrad(go,x.b2,D);
            mm(go,w(x.w2),dh,R,H,D);op(4,x.Z,dh,dz,dummy,R,H,0,R);
            mm(dz,x.a2,g(x.w1),H,D,R,1,0,false);biasGrad(dz,x.b1,H);mm(dz,w(x.w1),dn,R,D,H);
            normBack(x.R,x.n2,dn,tmp,x.g2,x.bn2);add(upstream,tmp,dr,R,D);
            mask(dr,go,R*D,key(step,i,2));mm(go,x.C,g(x.proj),D,D,R,1,0,false);biasGrad(go,x.pb,D);mm(go,w(x.proj),dc,R,D,D);
            // The last layer still owns the shared probability buffers. For earlier
            // layers reconstruct both buffers with the original step/dropout key.
            if(options.replayAttention&&j<L){
                att(0,x.Q,x.K,scores);
                attentionForward(x,key(step,i,1));
            }
            att(4,x.PD,dc,dv);att(3,dc,x.V,ddp);attentionBackward(x,key(step,i,1));
            att(6,ds,x.K,dq);att(7,ds,x.Q,dk);
            if(options.v22){
                uint64_t bytes=uint64_t(D)*D*4;
                e.dispatch(143,{dq,dk,qkvOutput,dv},{R,D,0,0},e.v2Groups(uint64_t(R)*D));computeBarrier();
                mm(qkvOutput,x.a1,qkvWeight,3*D,D,R,1);
                e.copyFrom(qkvWeight,g(x.q),bytes,0);e.copyFrom(qkvWeight,g(x.k),bytes,bytes);e.copyFrom(qkvWeight,g(x.v),bytes,2*bytes);e.barrier();
                e.copyAt(w(x.q),qkvWeight,bytes,0);e.copyAt(w(x.k),qkvWeight,bytes,bytes);e.copyAt(w(x.v),qkvWeight,bytes,2*bytes);e.barrier();
                mm(qkvOutput,qkvWeight,dn,R,D,3*D);
            }else{
                mm(dq,x.a1,g(x.q),D,D,R,1);mm(dk,x.a1,g(x.k),D,D,R,1);mm(dv,x.a1,g(x.v),D,D,R,1);
                mm(dq,w(x.q),s1,R,D,D);mm(dk,w(x.k),s2,R,D,D);add(s1,s2,tmp,R,D);
                mm(dv,w(x.v),s1,R,D,D);add(tmp,s1,dn,R,D);
            }
            normBack(x.x,x.n1,dn,tmp,x.g1,x.bn1);add(dr,tmp,downstream,R,D);
            if(!graph&&(!batchLayers()||(L-j)%3==2||j==1))e.submit();std::swap(upstream,downstream);
        }
        if(!graph)e.begin();mask(upstream,tmp,R*D,key(step,L,0));
        if(options.deepV22)op(27,tmp,tokens,g(emb),dhead,R,D,V,V);else{op(8,tmp,tokens,dembed,dummy,R,D,V,V);add(dembed,dhead,g(emb),V,D);}
        op(9,tmp,dummy,g(pos),dummy,R,D,T,T);if(!graph)e.submit();
    }
    void clearAccum(){if(options.accumulation==1)return;e.begin();for(auto& p:params)e.zero(p.acc);e.barrier();e.submit();}
    void accumulate(){if(options.accumulation==1)return;float scale=1.f/options.accumulation;U bits;std::memcpy(&bits,&scale,4);
        e.begin();for(auto& p:params){op(16,p.g,p.acc,p.accNext,dummy,p.count,bits,0,e.v2Groups(p.count));std::swap(p.acc,p.accNext);}e.submit();}
    size_t grad(const Param& p){return options.accumulation>1?p.acc:p.g;}
    float scheduled(U step){if(!options.schedule)return baseLR;if(step<=options.warmup)return baseLR*float(step)/std::max(1u,options.warmup);double x=std::min(1.,double(step-options.warmup)/std::max(1u,options.schedule-options.warmup));return float(options.minLR+(baseLR-options.minLR)*.5*(1+std::cos(3.141592653589793*x)));}
    void update(U step){
        U rateBits,clipBits;float maxNorm=options.clip;lr=scheduled(step);std::memcpy(&rateBits,&lr,4);std::memcpy(&clipBits,&maxNorm,4);
        e.begin();
        if(options.fastPath){
            U offset=0,invBits=0;float inv=1.f/lossScale;std::memcpy(&invBits,&inv,4);
            for(const auto& p:params){U groups=normGroups(p);e.dispatch(133,{grad(p),dummy,norms,dummy},{p.count,invBits,offset,options.dynamicScale?29u:20u},groups);offset+=groups;}
            computeBarrier();
            req(offset==normPartialCount,"Gradient partial count mismatch");
        }else for(U i=0;i<params.size();++i)op(12,grad(params[i]),dummy,norms,dummy,params[i].count,0,i,1);
        op(13,norms,dummy,clip,dummy,options.fastPath?normPartialCount:U(params.size()),clipBits,0,1);e.submit();
        // One scalar guard prevents nonfinite gradients from corrupting optimizer state.
        auto coef=e.download(clip);if(coef.size()!=1||!std::isfinite(coef[0])||coef[0]<=0)throw NumericError("Nonfinite gradient norm");
        if(options.dynamicScale)coef[0]/=lossScale;
        if(cpu){
            // All GPU gradients are complete. Do not change weight parity until every
            // tensor has succeeded. Any CPU error is fatal, never a mixed-scale retry.
            zero::Step controls(lr,options.decay,coef[0],step);
            for(size_t i=0;i<params.size();++i){
                auto& p=params[i];
                auto w=e.download(p.w),g=e.download(grad(p));
                cpu->update(w,g,moments[i],controls);
                e.upload(p.next,w);
                optimizerTransferBytes+=uint64_t(p.count)*12;
            }
            for(auto& p:params)std::swap(p.w,p.next);
        }else
        // Reuse one scaled-gradient scratch buffer; each dependency is explicit.
        for(size_t start=0;start<params.size();start+=64){
            e.begin();size_t end=std::min(start+64,params.size());U decayBits;std::memcpy(&decayBits,&options.decay,4);if(!options.fastPath)op(19,dummy,dummy,scaled,dummy,rateBits,decayBits,step,1);
            for(size_t i=start;i<end;++i){auto& p=params[i];
                if(options.fastPath){U coefBits;std::memcpy(&coefBits,&coef[0],4);::P extra{coefBits,decayBits,0,0};
                    e.dispatch(133,{p.w,grad(p),p.next,p.state},{p.count,rateBits,step,23},e.v2Groups(p.count),1,&extra);
                }else{op(18,grad(p),clip,scaled,dummy,p.count,0,0,e.v2Groups(p.count));
                    op(17,p.w,scaled,p.next,p.state,p.count,0,0,e.v2Groups(p.count));}
            }
            if(options.fastPath)computeBarrier();e.submit();for(size_t i=start;i<end;++i)std::swap(params[i].w,params[i].next);
        }
        packedValid.clear();if(needsWarm())tuningWarm=true;
        if(options.dynamicScale&&options.mixed&&++scaleGood>=options.scaleInterval){lossScale=std::min(float(options.scaleMax),lossScale*2);scaleGood=0;std::cout<<"loss_scale_grow="<<lossScale<<"\n";}
    }
    void sampleVram(){auto v=e.deviceLocalUsage();if(v>=0)vramPeak=std::max(vramPeak,v);}
    double readLoss(){auto a=e.download(losses);double s=0;for(float v:a){if(!std::isfinite(v))throw NumericError("Nonfinite loss");s+=v;}return s/R;}
    void save(std::ostream& f,bool gradients=false){
        auto put=[&](size_t id){auto v=e.download(id);f.write(reinterpret_cast<const char*>(v.data()),v.size()*4);req(bool(f),"Write failed");};
        if(gradients){put(logits);for(auto& p:params)put(p.g);}
        else for(auto& p:params)put(p.w);
    }
    void checkWriter(bool wait){
        if(!checkpointWriter.valid())return;
        if(!wait&&checkpointWriter.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return;
        auto t=std::chrono::steady_clock::now();checkpointDiskSeconds+=checkpointWriter.get();
        checkpointWaitSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    }
    std::array<U,4> scaleTrailer()const{U bits;std::memcpy(&bits,&lossScale,4);return {0x53434c32u,bits,scaleGood,U(options.mixed)};}
    void checkpoint(const std::filesystem::path& path,U step,uint64_t dataKey,bool blocking=false){
        if(options.checkpointV3){checkpointV3(path,step,dataKey,blocking);return;}
        if(options.asyncCheckpoint){
            checkWriter(true);
            req(!std::filesystem::exists(path),"Checkpoint exists");auto temp=path;temp+=".partial";req(!std::filesystem::exists(temp),"Partial checkpoint exists");
            auto t=std::chrono::steady_clock::now();
            U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&baseLR,4);
            std::array<U,12> header{0x32435442u,options.dynamicScale?2u:1u,B,T,D,A,L,V,db,lb,step,U(params.size())};
            std::vector<size_t> ids;size_t count=0;for(auto& p:params){ids.push_back(p.w);ids.push_back(p.state);count+=size_t(p.count)*3;}
            req(count<=size_t(1024)*1024*1024/4,"Async checkpoint host snapshot exceeds 1 GiB");
            if(options.deepV22&&!directStageAttempted){directStageAttempted=true;directStage=e.tryCheckpointStage(count*4);}
            std::unique_ptr<float[]> snapshot;const void* snapshotBytes=nullptr;
            if(directStage){snapshotBytes=e.downloadIntoStage(ids,directStage);++directSnapshots;}
            else{snapshot.reset(new float[count]);size_t offset=0;
                e.downloadSequenceBytes(ids,[&](const void* bytes,size_t n){req(n%4==0&&n/4<=count-offset,"Snapshot size mismatch");std::memcpy(snapshot.get()+offset,bytes,n);offset+=n/4;});
                req(offset==count,"Snapshot size mismatch");snapshotBytes=snapshot.get();}
            checkpointSnapshotSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();++asyncSnapshots;
            auto trailer=scaleTrailer();checkpointWriter=std::async(std::launch::async,[this,path,temp,header,dataKey,count,trailer,snapshotBytes,snapshot=std::move(snapshot)](){
                auto start=std::chrono::steady_clock::now();
                const char* raw=static_cast<const char*>(snapshotBytes);for(size_t i=0;i<count;++i){float v;std::memcpy(&v,raw+i*4,4);req(std::isfinite(v),"Nonfinite checkpoint snapshot");}
                req(!std::filesystem::exists(path)&&!std::filesystem::exists(temp),"Checkpoint path occupied");
                std::ofstream f(temp,std::ios::binary);req(bool(f),"Checkpoint open");
                // Overlap the compatible sequential FNV digest with disk I/O.
                // Both readers finish before the immutable stage can be recycled.
                auto calculate=[&](){uint64_t h=fnvBytes(14695981039346656037ull,header.data(),header.size()*4);h=fnvBytes(h,&dataKey,8);h=fnvBytes(h,raw,count*4);if(header[1]==2)h=fnvBytes(h,trailer.data(),trailer.size()*4);return h;};
                std::future<uint64_t> digest;
                if(options.v4)digest=std::async(std::launch::async,calculate);
                uint64_t h;
                f.write(reinterpret_cast<const char*>(header.data()),header.size()*4);f.write(reinterpret_cast<const char*>(&dataKey),8);
                f.write(raw,std::streamsize(count*4));if(header[1]==2)f.write(reinterpret_cast<const char*>(trailer.data()),trailer.size()*4);
                f.close();req(bool(f),"Checkpoint write/close");req(!std::filesystem::exists(path),"Checkpoint target occupied");
                if(digest.valid())h=digest.get();else h=calculate();
                std::filesystem::rename(temp,path);writeChecksum(path,h);
                return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            });
            return;
        }
        req(!std::filesystem::exists(path),"Checkpoint exists");
        auto temp=path;temp+=".partial";req(!std::filesystem::exists(temp),"Partial checkpoint exists");
        std::ofstream f(temp,std::ios::binary);req(bool(f),"Checkpoint open");
        uint64_t h=14695981039346656037ull;
        auto put=[&](const void* a,size_t n){f.write(static_cast<const char*>(a),n);req(bool(f),"Checkpoint write");h=fnvBytes(h,a,n);};
        U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&baseLR,4);
        std::array<U,12> header{0x32435442u,options.dynamicScale?2u:1u,B,T,D,A,L,V,db,lb,step,U(params.size())};
        put(header.data(),header.size()*4);put(&dataKey,8);
        if(cpu){
            for(size_t i=0;i<params.size();++i){
                auto w=e.download(params[i].w);
                for(const auto* a:{&w,&moments[i]}){
                    req(phoenix_host::allFinite(reinterpret_cast<const char*>(a->data()),4*a->size()),"Nonfinite checkpoint");
                    put(a->data(),4*a->size());
                }
            }
        }else if(options.fastPath){
            std::vector<size_t> ids;for(auto& p:params){ids.push_back(p.w);ids.push_back(p.state);}
            e.downloadSequence(ids,[&](const float* v,size_t n){for(size_t i=0;i<n;++i)req(std::isfinite(v[i]),"Nonfinite checkpoint");put(v,n*4);});
        }else for(auto& p:params)for(auto id:{p.w,p.state}){auto v=e.download(id);for(float x:v)req(std::isfinite(x),"Nonfinite checkpoint");put(v.data(),v.size()*4);}
        if(options.dynamicScale){auto trailer=scaleTrailer();put(trailer.data(),trailer.size()*4);}
        f.close();req(bool(f),"Checkpoint close");std::filesystem::rename(temp,path);writeChecksum(path,h);
    }
    // Apex Guard checkpoint integrity: FNV-1a 64 of every byte, in a sidecar so the V1/V2
    // checkpoint format is unchanged. Verified on restore when the sidecar exists.
    static uint64_t fnvBytes(uint64_t h,const void* data,size_t n){auto p=static_cast<const unsigned char*>(data);for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
    static void writeChecksum(const std::filesystem::path& path,uint64_t h){auto side=path;side+=".fnv1a64";std::ofstream o(side,std::ios::trunc);o<<std::hex<<h<<"\n";o.close();req(bool(o),"Checkpoint checksum write failed");}
    static void verifyChecksum(const std::filesystem::path& path){
        auto side=path;side+=".fnv1a64";if(!std::filesystem::exists(side)){std::cout<<"checkpoint_integrity=unverified_no_sidecar\n";return;}
        std::ifstream s(side);uint64_t want=0;s>>std::hex>>want;req(bool(s),"Checkpoint checksum sidecar unreadable");
        std::ifstream f(path,std::ios::binary);uint64_t h=14695981039346656037ull;std::vector<char> buf(1<<20);
        while(f.read(buf.data(),buf.size())||f.gcount())h=fnvBytes(h,buf.data(),size_t(f.gcount()));
        req(h==want,"Checkpoint integrity check failed (file differs from its .fnv1a64 sidecar)");std::cout<<"checkpoint_integrity=verified\n";
    }
    U restore(const std::filesystem::path& path,uint64_t dataKey,bool inference=false){
        verifyChecksum(path);
        std::ifstream f(path,std::ios::binary);req(bool(f),"Checkpoint open");
        auto get=[&](void* a,size_t n){f.read(static_cast<char*>(a),n);req(bool(f),"Checkpoint truncated");};
        std::array<U,12> h{};get(h.data(),h.size()*4);uint64_t key;get(&key,8);
        U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&baseLR,4);
        req(h[0]==0x32435442u&&(h[1]==1||h[1]==2)&&(h[1]!=2||inference||options.dynamicScale)&&(inference||h[2]==B)&&h[3]==T&&h[4]==D&&h[5]==A&&h[6]==L&&h[7]==V&&(inference||(h[8]==db&&h[9]==lb&&key==dataKey))&&h[11]==params.size(),"Checkpoint configuration or corpus mismatch");
        for(auto& p:params)for(auto id:{p.w,p.state}){
            if(cpu&&id==SIZE_MAX){
                auto& a=moments.at(size_t(&p-params.data()));
                get(a.data(),a.size()*4);
                for(float x:a)req(std::isfinite(x),"Nonfinite CPU state");
                continue;
            }
            Vec a(e.v2BufferBytes(id)/4);get(a.data(),a.size()*4);for(float x:a)req(std::isfinite(x),"Nonfinite checkpoint");e.upload(id,a);
        }
        if(h[1]==2){std::array<U,4> trailer{};get(trailer.data(),trailer.size()*4);float restored;std::memcpy(&restored,&trailer[1],4);int exponent=0;
            req(trailer[0]==0x53434c32u&&std::isfinite(restored)&&restored>=1&&restored<=16777216.f&&std::frexp(restored,&exponent)==.5f&&trailer[2]<128&&trailer[3]<=1&&(trailer[3]||restored==1.f),"Invalid precision checkpoint state");
            if(!inference){lossScale=restored;scaleGood=trailer[2];if(!trailer[3]){options.mixed=false;nativeHalfActive=false;matrixActive=false;}std::cout<<"loss_scale_restored="<<lossScale<<"\n";}}
        req(f.peek()==std::char_traits<char>::eof(),"Unexpected checkpoint data");return h[10];
    }
    void load(std::istream& f){
        for(auto& p:params){Vec a(p.count);f.read(reinterpret_cast<char*>(a.data()),a.size()*4);req(bool(f),"Weight file truncated");for(float v:a)req(std::isfinite(v),"Nonfinite weight");e.upload(p.w,a);}
        req(f.peek()==std::char_traits<char>::eof(),"Unexpected weight data");
    }
};
static std::vector<U> corpus(const std::filesystem::path& path,U vocab,U context,uint64_t& hash){
    std::ifstream f(path,std::ios::binary|std::ios::ate);req(bool(f),"Corpus open");
    auto bytes=f.tellg();req(bytes>0&&bytes%4==0&&bytes<=uint64_t(512)*1024*1024,"Invalid corpus size");
    std::vector<U> data(size_t(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(data.data()),bytes);req(bool(f)&&data.size()>context,"Invalid corpus read");
    for(U x:data){req(x<vocab,"Corpus token outside vocabulary");hash^=x;hash*=1099511628211ull;}
    hash^=data.size();hash*=1099511628211ull;return data;
}
static void selectBatch(Runtime& r,const std::vector<U>& data,U seed,bool defer=false){
    std::mt19937 rng(seed);std::uniform_int_distribution<size_t> pick(0,data.size()-r.T-1);
    Vec x(r.R),y(r.R);for(U b=0;b<r.B;b++){size_t offset=pick(rng);
        for(U t=0;t<r.T;t++){x[b*r.T+t]=float(data[offset+t]);y[b*r.T+t]=float(data[offset+t+1]);}}
    if(defer){r.batchX=std::move(x);r.batchY=std::move(y);}
    else r.batch(x,y);
}
static Options readOptions(const char* path){
    Options o;std::ifstream f(path);req(bool(f),"Options open");std::string line;std::map<std::string,bool> seen;
    while(std::getline(f,line)){if(line.empty()||line[0]=='#')continue;auto at=line.find('=');req(at!=std::string::npos,"Options syntax");auto k=line.substr(0,at),v=line.substr(at+1);req(!seen[k],"Duplicate option");seen[k]=true;
        auto u=[&](U max){return parse(v.c_str(),max);};auto fl=[&](){size_t end=0;float x=std::stof(v,&end);req(end==v.size()&&std::isfinite(x),"Invalid option number");return x;};
        if(k=="apex_v43")o.v43=u(3);
        else if(k=="attention_replay")o.replayAttention=u(1);
        else if(k=="trinity_peer")o.peer=u(1024);
        else if(k=="zero_adam")o.zeroAdam=u(1);
        else if(k=="zero_threads")o.zeroThreads=u(64);
        else if(k=="zero_vector")o.zeroVector=u(1);
        else if(k=="gemm_v6")o.v6=u(1);
        else if(k=="apex_v4")o.v4=u(3);else if(k=="apex_v42")o.v42=u(3);else if(k=="phoenix_arch")o.phoenixArch=v;else if(k=="phoenix_select")o.phoenixSelect=u(3);else if(k=="phoenix_select_budget_ms")o.phoenixBudgetMs=u(86400000);else if(k=="phoenix_kernel")o.phoenixKernel=v;else if(k=="phoenix_graph")o.phoenixGraph=u(1);else if(k=="phoenix_experimental")o.phoenixExperimental=u(1);else if(k=="phoenix_metrics")o.phoenixMetrics=u(1);else if(k=="checkpoint_v3")o.checkpointV3=u(1);else if(k=="checkpoint_keep")o.checkpointKeep=u(1000);else if(k=="checkpoint_cached")o.checkpointCached=u(1);else if(k=="checkpoint_chunk_mib")o.checkpointChunkMiB=u(1024);else if(k=="checkpoint_snapshot")o.checkpointSnapshot=v;else if(k=="loss_scale_init")o.scaleInit=u(1u<<24);else if(k=="loss_scale_max")o.scaleMax=u(1u<<24);else if(k=="loss_scale_interval")o.scaleInterval=u(128);else if(k=="accumulation")o.accumulation=u(32);else if(k=="warmup")o.warmup=u(100000);else if(k=="schedule")o.schedule=u(100000);else if(k=="min_lr")o.minLR=fl();else if(k=="decay")o.decay=fl();else if(k=="clip")o.clip=fl();else if(k=="interval")o.interval=u(100000);else if(k=="budget_mib")o.budget=uint64_t(u(65536))*1024*1024;else if(k=="pooled")o.pooled=u(1);else if(k=="optimized")o.optimized=u(1);else if(k=="recompute")o.recompute=u(1);else if(k=="autotune")o.autotune=u(1);else if(k=="mixed")o.mixed=u(1);else if(k=="fast_path")o.fastPath=u(1);else if(k=="profile_gpu")o.profileGpu=u(1);else if(k=="fused_qkv")o.fusedQkv=u(1);else if(k=="native_half")o.nativeHalf=u(1);else if(k=="rdna4")o.rdna4=u(1);else if(k=="matrix")o.matrix=u(1);else if(k=="matrix_wave")o.matrixWave=u(64);else if(k=="v22")o.v22=u(1);else if(k=="async_checkpoint")o.asyncCheckpoint=u(1);else if(k=="deep_v22")o.deepV22=u(1);else if(k=="graph_replay")o.graphReplay=u(1);else if(k=="profile_kernels")o.profileKernels=u(1);else if(k=="dynamic_scale")o.dynamicScale=u(1);else if(k=="apex_v3")o.apexV3=u(1);else if(k=="whole_step")o.wholeStep=u(1);else if(k=="apex_v31")o.apexV31=u(1);else if(k=="f16_accumulate")o.f16Acc=u(1);else if(k=="matrix_auto")o.matrixAuto=u(1);else if(k=="kernel_profile")o.profile=v;else if(k=="initial_weights")o.initial=v;else if(k=="stop_file")o.stop=v;else if(k=="cache_file")o.cache=v;else throw std::runtime_error("Unknown option: "+k);
    }
    // V4 owns the execution flags. 1: replay FP32, 2: half inputs, 3: packed partial sums.
    if(o.v4){
        req(!o.rdna4&&!o.matrix&&!o.nativeHalf&&!o.matrixAuto&&
            !o.recompute&&!o.profileGpu&&!o.profileKernels&&!o.autotune&&o.profile.empty(),
            "V4 requires dedicated execution settings");
        o.fastPath=o.fusedQkv=o.v22=o.deepV22=o.apexV31=o.asyncCheckpoint=true;
        o.mixed=o.dynamicScale=o.v4>1;
        o.f16Acc=o.v4==3;
        o.apexV3=o.graphReplay=o.v4==1;
        o.wholeStep=o.graphReplay&&o.accumulation==1;
        std::cout<<"apex_version=4.1.0-alpha1 apex_v4="<<o.v4<<" packed_partial="<<o.f16Acc<<std::endl;
    }
    req(!o.replayAttention||o.v43,"attention_replay requires Supernova");
    req(!o.v43||(!o.v42&&!o.v4),"Select one Apex version");
    req(!o.zeroAdam||(o.v43&&o.zeroThreads&&!o.checkpointV3&&!o.checkpointKeep),"Zero requires apex_v43, positive threads and synchronous checkpoints without retention");
    req(!o.v6||o.v43>1,"gemm_v6 requires Supernova mixed or packed precision");
    if(o.v43)o.v42=o.v43;
    // V4.2 Phoenix owns the same flags as V4.1 (1: FP32 replay, 2: mixed, 3: packed) plus the
    // dispatcher, GEMM V5 selection, Graph V2 for half precision and Checkpoint Engine V3.
    if(o.v42){
        req(!o.v4&&!o.rdna4&&!o.matrix&&!o.nativeHalf&&!o.matrixAuto&&!o.recompute&&!o.profileGpu&&!o.profileKernels&&!o.autotune&&o.profile.empty(),
            "V4.2 requires dedicated execution settings (no apex_v4, rdna4, matrix, native_half, matrix_auto, recompute, profiling, autotune or kernel_profile)");
        o.fastPath=o.fusedQkv=o.v22=o.deepV22=o.apexV31=o.asyncCheckpoint=true;
        o.mixed=o.dynamicScale=o.v42>1;o.f16Acc=o.v42==3;
        o.apexV3=o.graphReplay=o.v42==1;o.wholeStep=o.graphReplay&&o.accumulation==1;
        if(!seen["checkpoint_v3"])o.checkpointV3=true;
        if(o.zeroAdam){
            o.wholeStep=o.phoenixGraph=o.asyncCheckpoint=o.checkpointV3=false;
        }
        if(o.v43)std::cout<<"apex_version=4.3.0-supernova apex_v43="<<o.v43<<" gemm_v6="<<o.v6<<" zero_adam="<<o.zeroAdam<<std::endl;
        else std::cout<<"apex_version=4.2.0-phoenix apex_v42="<<o.v42<<" packed_partial="<<o.f16Acc<<std::endl;
    }
    for(const char* key:{"phoenix_select","phoenix_select_budget_ms","phoenix_kernel","phoenix_graph","phoenix_experimental"})req(!seen[key]||o.v42>1,"Phoenix kernel selection and Graph V2 options require apex_v42=2 or 3");
    req(o.scaleInit>=1&&(o.scaleInit&(o.scaleInit-1))==0&&o.scaleMax>=1&&(o.scaleMax&(o.scaleMax-1))==0&&o.scaleInit<=o.scaleMax&&o.scaleInterval>=1&&((!seen["loss_scale_init"]&&!seen["loss_scale_interval"]&&!seen["loss_scale_max"])||o.dynamicScale),"loss_scale_init/loss_scale_max must be powers of two (init <= max <= 2^24), loss_scale_interval 1..128; all require dynamic scaling");
    req(o.checkpointSnapshot=="auto"||o.checkpointSnapshot=="device"||o.checkpointSnapshot=="host","checkpoint_snapshot must be auto, device or host");
    req(o.checkpointChunkMiB>=1&&(!o.checkpointV3||o.fastPath),"checkpoint_v3 requires fast_path=1 and checkpoint_chunk_mib >= 1");
    // Apex V3.1: FP32 runs use the V3 kernels; mixed runs use the V3.1 FP16 kernels.
    if(o.apexV31&&!o.mixed)o.apexV3=true;
    req((!o.apexV31||(o.deepV22&&!o.rdna4))&&(!o.f16Acc||(o.apexV31&&o.mixed))&&(!o.matrixAuto||(o.apexV31&&o.mixed&&!o.matrix&&!o.nativeHalf))&&(o.profile.empty()||o.apexV3||o.apexV31),"Invalid options: apex_v31 needs deep_v22 (non-RDNA4); f16_accumulate and matrix_auto need apex_v31 with mixed=1; kernel_profile needs apex_v3 or apex_v31");
    req(o.accumulation&&o.warmup<=o.schedule&&o.minLR>=0&&o.decay>=0&&o.decay<=1&&o.clip>0&&!(o.mixed&&o.autotune)&&(!o.nativeHalf||o.mixed)&&(!o.fusedQkv||o.fastPath)&&(!o.rdna4||o.fastPath)&&(!o.matrix||(o.rdna4&&o.mixed&&!o.nativeHalf))&&(o.matrixWave==32||o.matrixWave==64)&&(!o.v22||(o.fastPath&&!o.rdna4))&&(!o.asyncCheckpoint||o.fastPath)&&(!o.deepV22||o.v22)&&(!o.graphReplay||(o.deepV22&&!o.mixed&&(!o.autotune||o.apexV3)&&!o.recompute&&!o.profileGpu&&!o.profileKernels))&&(!o.apexV3||(o.deepV22&&!o.mixed&&!o.rdna4))&&(!o.wholeStep||(o.apexV3&&o.accumulation==1&&!o.dynamicScale&&!o.recompute&&!o.profileKernels&&!o.profileGpu))&&(!o.profileKernels||!o.autotune)&&(!o.dynamicScale||(o.v22&&o.mixed&&!o.graphReplay)),"Invalid options");return o;
}
static U g_lastStep=0;
int main(int argc,char** argv){try{
    Options opt;if(argc>=14&&std::string(argv[argc-2])=="--options"){opt=readOptions(argv[argc-1]);argc-=2;}
    bool generateMode=argc==17&&std::string(argv[12])=="--generate";
    bool dataMode=(argc==16||argc==17)&&std::string(argv[12])=="--corpus";
    req(argc==12||argc==14||dataMode||generateMode,"Usage: biocompute_apex_v2 B T D heads layers vocab steps shader_dir device dropout lr [weights.bin evidence.bin | --corpus train.u32 val.u32 checkpoint.bin [resume.bin]]");
    U B=parse(argv[1],8),T=parse(argv[2],128),D=parse(argv[3],(opt.v4||opt.v42)?1024:640),A=parse(argv[4],32),L=parse(argv[5],opt.v43?27:(opt.v4||opt.v42)?11:10),V=parse(argv[6],8000),steps=parse(argv[7],100000),device=parse(argv[9],1024);
    size_t end=0;float dropout=std::stof(argv[10],&end);req(end==std::strlen(argv[10]),"Invalid dropout");float lr=std::stof(argv[11],&end);req(end==std::strlen(argv[11]),"Invalid LR");
    req(steps&&B&&T&&D&&A&&L&&V&&opt.minLR<=lr,"Positive config required");req(opt.accumulation==1||dataMode,"Accumulation requires corpus mode");req(!opt.dynamicScale||dataMode,"Dynamic scaling requires corpus mode");
    uint64_t dataKey=14695981039346656037ull;std::vector<U> train,val;
    if(dataMode){train=corpus(argv[13],V,T,dataKey);val=corpus(argv[14],V,T,dataKey);req(!std::filesystem::equivalent(argv[13],argv[14]),"Train and validation paths identical");req(!std::filesystem::exists(argv[15]),"Output exists");}
    if(opt.peer!=UINT32_MAX){
        req(dataMode&&opt.v43==1&&opt.accumulation==2&&opt.peer!=device,
            "Trinity requires FP32 Supernova corpus mode, two microbatches and different adapters");
    }
    Runtime r;r.options=opt;r.init(argv[8],device,B,T,D,A,L,V,dropout,lr);r.e.memoryReport();r.sampleVram();
    if(generateMode){req(B==1,"Generation requires batch 1");r.restore(argv[13],0,true);r.drop=0;uint64_t hash=0; 
        std::ifstream in(argv[14],std::ios::binary|std::ios::ate);req(bool(in),"Prompt open");auto bytes=in.tellg();req(bytes>0&&bytes%4==0&&bytes<=4*100000,"Invalid prompt");std::vector<U> ids(size_t(bytes)/4);in.seekg(0);in.read(reinterpret_cast<char*>(ids.data()),bytes);req(bool(in),"Prompt read");for(U id:ids)req(id<V,"Prompt token");U count=parse(argv[16],1024);req(count&&!std::filesystem::exists(argv[15]),"Invalid generation output");std::vector<U> result; 
        for(U i=0;i<count;i++){U len=U(std::min<size_t>(T,ids.size()));Vec x(T,0),y(T,0);for(U j=0;j<len;j++)x[j]=float(ids[ids.size()-len+j]);r.batch(x,y);r.forward(i);auto logits=r.e.download(r.logits);auto begin=logits.begin()+size_t(len-1)*V;U token=U(std::max_element(begin,begin+V)-begin);ids.push_back(token);result.push_back(token);} 
        std::ofstream out(argv[15],std::ios::binary);out.write(reinterpret_cast<const char*>(result.data()),result.size()*4);req(bool(out),"Generation write");r.e.savePipelineCache();std::cout<<"generated_tokens="<<count<<"\\nPASS\\n";return 0;}
    if(dataMode){auto mix=[&](U x){dataKey^=x;dataKey*=1099511628211ull;};if(opt.accumulation!=1||opt.schedule||opt.decay!=.01f||opt.clip!=1.f){mix(opt.accumulation);mix(opt.warmup);mix(opt.schedule);for(float x:{opt.minLR,opt.decay,opt.clip}){U bits;std::memcpy(&bits,&x,4);mix(bits);}}}
    U startStep=0;
    if(dataMode&&argc==17)startStep=r.restore(argv[16],dataKey);
    req(startStep<steps,"Resume step must precede target step");if(!opt.initial.empty()){req(!startStep&&dataMode&&argc!=17,"Initial weights require a fresh corpus run");std::ifstream f(opt.initial,std::ios::binary);req(bool(f),"Initial weights open");r.load(f);}
    if(argc==14){std::ifstream f(argv[12],std::ios::binary);req(bool(f),"Cannot read weights");r.load(f);}
    if(!dataMode){Vec x(B*T),y(B*T);for(U i=0;i<B*T;++i){x[i]=float(i%V);y[i]=float((i+1)%V);}r.batch(x,y);}
    std::unique_ptr<Runtime> peer;
    uint64_t peerBytes=0;
    auto broadcast=[&]{
        for(size_t i=0;i<r.params.size();++i){
            auto& a=r.params[i];auto& b=peer->params.at(i);
            req(a.name==b.name&&a.count==b.count,"Replica parameter mismatch");
            peer->e.upload(b.w,r.e.download(a.w));
            peerBytes+=uint64_t(a.count)*8;
        }
        peer->packedValid.clear();
    };
    if(opt.peer!=UINT32_MAX){
        peer.reset(new Runtime);
        peer->options=opt;
        peer->options.cache.clear();
        peer->options.accumulation=1;
        peer->options.wholeStep=false;
        peer->options.zeroAdam=false;
        peer->init(argv[8],opt.peer,B,T,D,A,L,V,dropout,lr);
        broadcast();
        std::cout<<"trinity_peer="<<opt.peer<<" trinity_mode=synchronous_fp32 microbatches=2\n";
    }
    std::ofstream evidence;
    if(argc==14){req(!std::filesystem::exists(argv[13]),"Evidence already exists");evidence.open(argv[13],std::ios::binary);req(bool(evidence),"Cannot write evidence");}
    using Clock=std::chrono::steady_clock;
    r.e.setGpuProfiling(opt.profileGpu&&!opt.autotune);r.e.setKernelProfiling(opt.profileKernels);
    auto start=Clock::now();double initial=0;
    const auto initialSubmissions=r.e.submissionCount();const auto initialSyncMs=r.e.submissionWallMs();
    double fusedSeconds=0,batchSeconds=0,forwardSeconds=0,backwardSeconds=0,lossSeconds=0,optimizerSeconds=0,checkpointSeconds=0,validationSeconds=0,finalForwardSeconds=0;
    auto charge=[](double& dst,Clock::time_point t){dst+=std::chrono::duration<double>(Clock::now()-t).count();};
    std::cout<<"fast_path="<<opt.fastPath<<" grouped_layers="<<r.batchLayers()<<" apex_v22="<<opt.v22<<" apex_v3="<<r.v3Active<<" whole_step="<<opt.wholeStep<<" v22_gemm_candidates="<<r.v22Gemm<<" async_checkpoint="<<r.options.asyncCheckpoint<<" deep_v22="<<opt.deepV22<<" graph_replay="<<opt.graphReplay<<"\n";
    U completed=startStep;
    for(U step=startStep;step<steps;++step){
        r.checkWriter(false);{auto tick=Clock::now();r.pumpCheckpoint(false);charge(checkpointSeconds,tick);}
        double loss=0;
        for(;;){
            try{
                auto tick=Clock::now();r.clearAccum();charge(optimizerSeconds,tick);loss=0;bool fused=false;
                // Separate Vulkan instances/queues. The primary owns the optimizer and
                // checkpoint. Reduce in the exact order of the serial two-batch path.
                std::future<double> remote;
                if(peer){
                    remote=std::async(std::launch::async,[&,serial=step*2+1]{
                        selectBatch(*peer,train,42u+serial*0x9e3779b9u);
                        peer->forward(serial);
                        peer->backward(serial);
                        return peer->readLoss();
                    });
                }
                for(U micro=0;micro<(peer?1u:opt.accumulation);++micro){
                    U serial=step*opt.accumulation+micro;
                    tick=Clock::now();if(dataMode)selectBatch(r,train,42u+serial*0x9e3779b9u,opt.v43&&r.phoenixReady());charge(batchSeconds,tick);
                    if(r.fusedReady()){tick=Clock::now();loss=r.fusedStep(serial,step+1);charge(fusedSeconds,tick);fused=true;break;}
                    if(r.phoenixReady()){tick=Clock::now();loss=r.phoenixStep(serial,step+1);charge(fusedSeconds,tick);fused=true;break;}
                    tick=Clock::now();r.forward(serial);charge(forwardSeconds,tick);
                    tick=Clock::now();r.backward(serial);charge(backwardSeconds,tick);
                    tick=Clock::now();loss+=r.readLoss()/opt.accumulation;charge(lossSeconds,tick);
                    tick=Clock::now();r.accumulate();charge(optimizerSeconds,tick);
                }
                if(peer){
                    tick=Clock::now();
                    loss+=remote.get()*.5;
                    for(size_t i=0;i<r.params.size();++i){
                        auto& p=r.params[i];
                        r.e.upload(p.g,peer->e.download(peer->params[i].g));
                        peerBytes+=uint64_t(p.count)*8;
                    }
                    r.accumulate();
                    charge(optimizerSeconds,tick);
                }
                if(step==startStep&&evidence.is_open())r.save(evidence,true);
                if(fused)break;
                tick=Clock::now();r.update(step+1);if(peer)broadcast();charge(optimizerSeconds,tick);break;
            }catch(const NumericError& ex){
                if(!r.options.mixed||evidence.is_open())throw;
                if(r.options.dynamicScale&&r.lossScale>1.f){r.lossScale*=.5f;r.scaleGood=0;++r.scaleRetries;std::cout<<"loss_scale_retry="<<r.lossScale<<" reason="<<ex.what()<<std::endl;continue;}
                r.precisionFallback(ex.what());
            }
        }
        if(step==startStep)initial=loss;
        completed=step+1;g_lastStep=completed;if(completed-startStep<=2)r.sampleVram();double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"step="<<completed<<" loss="<<loss<<" lr="<<r.lr<<" tokens_per_second="<<(double(completed-startStep)*r.R*opt.accumulation/std::max(.000001,elapsed))<<std::endl;
        if(dataMode&&opt.interval&&completed%opt.interval==0&&completed<steps){auto periodic=std::filesystem::path(argv[15]);r.checkpointBase=periodic;periodic+=".step"+std::to_string(completed);auto tick=Clock::now();r.checkpoint(periodic,completed,dataKey);charge(checkpointSeconds,tick);}
        if(dataMode&&!opt.stop.empty()&&std::filesystem::exists(opt.stop)){std::cout<<"stop_requested=1 checkpointing=1"<<std::endl;break;}
    }
    double trainSeconds=std::chrono::duration<double>(Clock::now()-start).count();
    const double trainedTokens=double(completed-startStep)*r.R*opt.accumulation;
    auto tick=Clock::now();r.forward(completed*opt.accumulation);double last=r.readLoss();charge(finalForwardSeconds,tick);
    if(evidence.is_open())r.save(evidence);
    std::cout<<"initial_loss="<<initial<<" final_loss="<<last<<" training_wall_seconds="<<trainSeconds<<" training_tokens="<<trainedTokens<<"\n";
    if(dataMode){
        tick=Clock::now();r.drop=0;double mean=0;for(U i=0;i<4;++i){selectBatch(r,val,713u+i);r.forward(i);mean+=r.readLoss();}r.drop=dropout;
        charge(validationSeconds,tick);
        std::cout<<"validation_loss="<<mean/4<<" validation_batches=4\n";tick=Clock::now();r.checkpoint(argv[15],completed,dataKey,true);charge(checkpointSeconds,tick);
    }
    r.sampleVram();
    auto writerTick=Clock::now();r.checkWriter(true);r.pumpCheckpoint(true);charge(checkpointSeconds,writerTick);
    r.e.savePipelineCache();r.saveWinners();r.phoenixSaveCache();
    const double totalSeconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::cout<<"training_wall_seconds_including_validation="<<totalSeconds<<" end_to_end_tokens_per_second="<<trainedTokens/std::max(.000001,totalSeconds)<<"\n";
    if(opt.v43)std::cout<<"grouped_inputs="<<r.groupedInputs<<" attention_replay_saved_bytes="<<(opt.replayAttention?uint64_t(r.P)*8*(L-1):0)<<"\n";
    if(peer)std::cout<<"trinity_transfer_bytes="<<peerBytes<<"\n";
    if(r.cpu)std::cout<<"zero_transfer_bytes="<<r.optimizerTransferBytes<<"\n";
    std::cout<<"profile_batch_s="<<batchSeconds<<" profile_forward_s="<<forwardSeconds<<" profile_backward_s="<<backwardSeconds<<" profile_loss_s="<<lossSeconds<<" profile_optimizer_s="<<optimizerSeconds<<" profile_checkpoint_s="<<checkpointSeconds<<" profile_validation_s="<<validationSeconds<<" profile_final_forward_s="<<finalForwardSeconds<<" profile_sync_submissions="<<r.e.submissionCount()-initialSubmissions<<" profile_sync_wall_ms="<<r.e.submissionWallMs()-initialSyncMs<<" profile_gpu_samples="<<r.e.gpuSampleCount()<<" profile_gpu_ms="<<r.e.gpuElapsedMs()<<" descriptor_hits="<<r.e.descriptorHitCount()<<" descriptor_allocations="<<r.e.descriptorAllocationCount()<<" matrix_calls="<<r.matrixCalls<<" matrix_shape_fallbacks="<<r.matrixFallbacks<<" qkv_backward_calls="<<r.qkvBackwardCalls<<" async_snapshots="<<r.asyncSnapshots<<" checkpoint_snapshot_s="<<r.checkpointSnapshotSeconds<<" checkpoint_disk_s="<<r.checkpointDiskSeconds<<" checkpoint_wait_s="<<r.checkpointWaitSeconds<<" graph_records="<<r.e.graphRecordCount()<<" graph_replays="<<r.e.graphReplayCount()<<" activation_aliases="<<r.activationAliases<<" direct_snapshots="<<r.directSnapshots<<" small_uploads="<<r.e.smallUploadCount()<<" loss_scale="<<r.lossScale<<" loss_scale_retries="<<r.scaleRetries<<" apex_v3_calls="<<r.v3Calls<<" fused_steps="<<r.fusedSteps<<" profile_fused_step_s="<<fusedSeconds<<" v31_fp16_calls="<<r.v31HalfCalls<<" profile_kernel_calls="<<r.profileCalls<<" barriers_elided="<<r.barriersElided<<" vram_process_usage_peak_bytes="<<(r.vramPeak>=0?std::to_string(r.vramPeak):std::string("unavailable"))<<"\n";
    if(opt.v4||opt.v42){
        const double active=batchSeconds+forwardSeconds+backwardSeconds+lossSeconds+optimizerSeconds+fusedSeconds;
        std::cout<<"v4_active_s="<<active<<" v4_active_tps="<<trainedTokens/std::max(1e-6,active)
                 <<" v4_train_tps="<<trainedTokens/std::max(1e-6,trainSeconds)
                 <<" v4_effective_precision="<<(r.options.mixed?(opt.f16Acc?"packed16":"mixed32"):"fp32")<<"\n";
        if(opt.v42){
            uint64_t paramCount=0;for(auto& p:r.params)paramCount+=p.count;
            const auto& pr=r.e.phoenixArch();const double activeTps=trainedTokens/std::max(1e-6,active);
            auto mfu=[&](double flops,bool half){double peak=phoenix::peakTflops(pr,half);return !peer&&peak>0?std::to_string(100.0*activeTps*flops/(peak*1e12)):std::string("unavailable");};
            const bool half=r.options.mixed;
            std::cout<<"v42_active_tps="<<activeTps<<" v42_train_tps="<<trainedTokens/std::max(1e-6,trainSeconds)<<" v42_end_to_end_tps="<<trainedTokens/std::max(.000001,totalSeconds)
                     <<" v42_parameters="<<paramCount<<" v42_mfu_6n_pct_vs_fp32_peak="<<mfu(phoenix::flops6N(double(paramCount)),false)
                     <<" v42_mfu_6n_pct_vs_active_precision_peak="<<mfu(phoenix::flops6N(double(paramCount)),half)
                     <<" v42_mfu_attention_pct_vs_fp32_peak="<<mfu(phoenix::flopsWithAttention(double(paramCount),r.L,r.T,r.D),false)
                     <<" v42_mfu_basis=nominal_datasheet_peak v42_arch="<<pr.key
                     <<" phoenix_v5_calls="<<r.v5Calls<<" phoenix_measured="<<r.phoenixMeasured<<" phoenix_rejected="<<r.phoenixRejected<<" phoenix_cache_hits="<<r.phoenixCacheHits
                     <<" phoenix_cache_rejected="<<r.phoenixCacheRejected<<" phoenix_select_submissions="<<r.phoenixSelectSubmissions<<" phoenix_select_seconds="<<r.phoenixSelectSeconds<<" phoenix_select_budget_s="<<r.phoenixBudget()<<" sync_submissions_excluding_selection="<<(r.e.submissionCount()-initialSubmissions-r.phoenixSelectSubmissions)<<" overflow_skips="<<r.overflowSkips<<" precision_fallbacks="<<r.precisionFallbacks<<"\n";
        }
    }
    if(r.ckpt){auto& t=r.ckpt->timers;std::cout<<"checkpoint_v3_published_count="<<t.published<<" checkpoint_v3_chunks="<<t.chunks<<" checkpoint_v3_bytes="<<t.bytes<<" checkpoint_v3_device_snapshots="<<t.deviceSnapshots<<" checkpoint_v3_host_streams="<<t.hostStreams
        <<" checkpoint_v31_copy_s="<<t.copy<<" checkpoint_v31_hash_s="<<t.hash<<" checkpoint_v31_validate_s="<<t.validate<<" checkpoint_v31_sync_s="<<t.sync
        <<" checkpoint_v3_snapshot_s="<<t.snapshot<<" checkpoint_v3_transfer_s="<<t.transfer<<" checkpoint_v3_serialize_s="<<t.serialize<<" checkpoint_v3_checksum_s="<<t.checksum<<" checkpoint_v3_blocking_s="<<t.blocking
        <<" checkpoint_v3_stale_partials_removed="<<t.removedPartials<<" checkpoint_v3_retention_removed="<<t.retentionDeleted<<"\n";}
    r.e.kernelReport();r.e.memoryReport();
    // One machine-readable record for Catalyst's application-metric protocol.
    std::cout<<"CATALYST_METRICS {\"end_to_end_tokens_per_second\":"<<trainedTokens/std::max(.000001,totalSeconds)<<",\"training_tokens\":"<<trainedTokens<<",\"training_wall_seconds\":"<<trainSeconds<<"}\n";
    std::cout<<"PASS\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";std::cout<<"fatal_error_after_step="<<g_lastStep<<"\n";return 1;}}
