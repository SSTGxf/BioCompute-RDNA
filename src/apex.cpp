#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
// Independent binary16 rounding for finite normal/subnormal results.
// Benchmark inputs restricted to [-1,1]; no overflow in these GEMMs.
static float roundHalf(float x){
    if(x==0)return x;
    double a=std::abs(double(x));int exponent=0;std::frexp(a,&exponent);
    double step=std::ldexp(1.0,std::max(exponent-11,-24));
    double scaled=a/step,lo=std::floor(scaled),fraction=scaled-lo;
    if(fraction>.5||(fraction==.5&&std::fmod(lo,2.)!=0))++lo;
    return std::copysign(float(lo*step),x);
}
static Vec roundedReference(const Vec& a,const Vec& b,const Vec& bias,U m,U n,U k,U flags){
    Vec out(size_t(m)*n);
    for(U r=0;r<m;++r)for(U col=0;col<n;++col){
        double sum=0;
        for(U j=0;j<k;++j)sum+=roundHalf(a[size_t(r)*k+j]*b[size_t(j)*n+col]);
        if(flags&2)sum+=bias[col];if(flags&4)sum=std::max(sum,0.);
        out[size_t(r)*n+col]=float(sum);
    }return out;
}
struct Candidate{int id;std::vector<double> gpu,wall;};
static double percentile(std::vector<double> x,double p){std::sort(x.begin(),x.end());double i=p*(x.size()-1);size_t l=size_t(i);return x[l]+(x[std::min(l+1,x.size()-1)]-x[l])*(i-l);}
int main(int argc,char** argv){try{
    req(argc==11||argc==12,"Usage: biocompute_apex fp32|packed|native|native-rounded M N K shader_dir device_index auto|baseline|config_0_to_35 repeats batch plain|bias|relu [seed]");
    std::string mode=argv[1],choice=argv[7],ep=argv[10];
    req(mode=="fp32"||mode=="packed"||mode=="native"||mode=="native-rounded","Invalid precision");
    req(ep=="plain"||ep=="bias"||ep=="relu","Invalid epilogue");
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024),device=parse(argv[6],1024);
    U reps=parse(argv[8],100),batch=parse(argv[9],16),seed=argc==12?parse(argv[11],UINT32_MAX):42;
    req(m&&n&&k&&reps>=3&&batch,"Invalid shape or sample count");
    U prec=mode=="fp32"?0u:mode=="packed"?1u:2u,align=prec?8u:4u;
    bool native=prec==2,rounded=mode=="native-rounded";
    bool aligned=n%align==0&&k%align==0;
    int only=choice=="auto"?-2:choice=="baseline"?-1:int(parse(argv[7],35));
    req(only<0||aligned,"Apex configuration requires aligned strides");
    U flags=(prec?1u:0u)|(ep=="bias"?2u:ep=="relu"?6u:0u);
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,argv[5],4*std::max({ac,bc,cc,size_t(n)}),true);
    if(native&&!e.hasNativeHalf()){std::cout<<"SKIP: native FP16 unavailable\n";return 77;}
    e.setDescriptorReuse(true);
    std::mt19937 rng(seed);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias=randomVec(n,rng);
    if(prec)for(auto* x:{&av,&bv})for(auto& v:*x)v=std::round(v*(native&&!rounded?16:1024))/(native&&!rounded?16:1024);
    auto a=e.floats(ac),b=e.floats(bc),c=e.floats(cc),d=e.floats(n);
    e.upload(a,av);e.upload(b,bv);e.upload(d,bias);
    if(prec){auto pa=e.floats((ac+1)/2),pb=e.floats((bc+1)/2);
        e.begin();e.pack(a,pa,U(ac));e.pack(b,pb,U(bc));e.barrier();e.submit();a=pa;b=pb;}
    auto ref=rounded?roundedReference(av,bv,bias,m,n,k,flags):cpuGemm(av,bv,bias,m,n,k,flags);
    // Strong control: v0.9.2 variant 6 for aligned FP32, otherwise variant 2.
    U baseline=(!prec&&aligned&&e.hasVariant(6))?6u:e.hasVariant(2,native)?2u:0u;
    std::vector<Candidate> candidates;
    if(only<0)candidates.push_back({-1,{},{}});
    if(aligned&&only!=-1)for(U i=0;i<36;++i)if(only==-2||only==int(i)){
        if(e.loadApex(argv[5],i,prec))candidates.push_back({int(i),{},{}});
        else std::cout<<"unavailable_config="<<i<<"\n";
    }
    req(!candidates.empty(),"No eligible candidates");
    auto emit=[&](int id){if(id<0)e.gemm(a,b,c,d,m,n,k,flags,native,baseline);
                         else e.apexGemm(a,b,c,d,m,n,k,flags,U(id),prec);};
    auto execute=[&](int id,U count){
        e.begin();e.poison(c);e.barrier();e.startTime();
        for(U j=0;j<count;++j){if(j)e.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_WRITE_BIT);emit(id);}
        e.endTime();e.barrier();auto t=e.submit(true);
        compare(e.download(c),ref,.002,.0002,"apex_reference");return t;
    };
    for(auto& q:candidates)execute(q.id,1);
    for(U r=0;r<reps+2;++r)for(size_t j=0;j<candidates.size();++j){
        auto& q=candidates[(j+r)%candidates.size()];auto t=execute(q.id,batch);
        if(r>=2){q.wall.push_back(t[0]/batch);if(t[1]>0&&std::isfinite(t[1]))q.gpu.push_back(t[1]/batch);}
    }
    bool gpu=std::all_of(candidates.begin(),candidates.end(),[&](const auto& q){return q.gpu.size()==reps;});
    std::cout<<std::setprecision(12)<<"apex_shape="<<m<<"x"<<n<<"x"<<k<<" precision="<<mode<<" epilogue="<<ep
             <<" timing_source="<<(gpu?"gpu":"submit")<<" batch="<<batch<<" seed="<<seed<<" baseline_variant="<<baseline<<" eligible_candidates="<<candidates.size()<<"\n";
    double best=std::numeric_limits<double>::infinity(),base=0;int winner=-1;
    for(auto& q:candidates){
        auto& t=gpu?q.gpu:q.wall;double med=median(t);req(med>0&&std::isfinite(med),"Invalid timing");
        if(q.id==-1)base=med;if(med<best){best=med;winner=q.id;}
        std::cout<<"apex_config="<<q.id<<" median_ms="<<med<<" p10_ms="<<percentile(t,.1)<<" p90_ms="<<percentile(t,.9)
                 <<" submit_median_ms="<<median(q.wall)<<" effective_GFLOPS="<<2.*m*n*k/(med*1e6);
        if(q.id>=0)std::cout<<" depth="<<(8u<<((q.id%18)/6))<<" workgroup="<<(32u<<(((q.id%18)/2)%3))<<" swizzle="<<(q.id%2)<<" pingpong="<<(q.id>=18);
        std::cout<<"\n";
    }
    if(base>0&&base<=best*1.03){winner=-1;best=base;}
    std::cout<<"selected_apex_config="<<winner<<" selected_ms="<<best;
    if(base>0)std::cout<<" speedup_vs_v092="<<base/best;
    std::cout<<"\n";e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
