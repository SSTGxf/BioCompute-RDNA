#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
static float decode8(U x){
    U e=(x>>3)&15,m=x&7;
    float v=e?std::ldexp(1.f+float(m)/8,int(e)-7):std::ldexp(float(m),-9);
    return x&128?-v:v;
}
static U encode8(float x){
    // Exhaustive nearest representable finite positive E4M3FN value, ties even.
    float a=std::abs(x),best=std::numeric_limits<float>::infinity();U code=0;
    for(U i=0;i<127;++i){float error=std::abs(a-decode8(i));
        if(error<best||(error==best&&!(i&1))){best=error;code=i;}}
    return code|(std::signbit(x)?128u:0u);
}
static Vec packed(Vec& values,bool fp8){
    U width=fp8?4u:2u;std::vector<U> words((values.size()+width-1)/width,0);
    for(size_t i=0;i<values.size();++i){
        U code;
        if(fp8){code=encode8(values[i]);values[i]=decode8(code);}
        else{U bits;std::memcpy(&bits,&values[i],4);
            code=(bits+0x7fffu+((bits>>16)&1u))>>16;bits=code<<16;std::memcpy(&values[i],&bits,4);}
        words[i/width]|=code<<((i%width)*(fp8?8:16));
    }
    Vec raw(words.size());std::memcpy(raw.data(),words.data(),words.size()*4);return raw;
}
int main(int argc,char** argv){try{
    req(argc==9,"Usage: biocompute_apex_extra split|bf16|fp8 M N K shader_dir device_index splits repeats");
    std::string mode=argv[1];req(mode=="split"||mode=="bf16"||mode=="fp8","Invalid mode");
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024),device=parse(argv[6],1024),splits=parse(argv[7],16),reps=parse(argv[8],100);
    bool split=mode=="split",fp8=mode=="fp8";
    req(m&&n&&k&&reps>=3&&(!split||(splits>=2&&splits<=k)),"Invalid shape/splits");
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,argv[5],4*std::max({ac,bc,cc,size_t(n)}),true);
    e.setDescriptorReuse(true);
    std::mt19937 rng(49);Vec a=randomVec(ac,rng),b=randomVec(bc,rng),bias=randomVec(n,rng);
    Vec rawA=a,rawB=b;
    if(!split){rawA=packed(a,fp8);rawB=packed(b,fp8);}
    auto ia=e.floats(rawA.size()),ib=e.floats(rawB.size()),ic=e.floats(cc),id=e.floats(n);
    e.upload(ia,rawA);e.upload(ib,rawB);e.upload(id,bias);
    size_t scratch=0;
    if(split){e.loadExtra(argv[5],127,"apex_split.spv");e.loadExtra(argv[5],128,"apex_split_reduce.spv");scratch=e.floats(cc*splits);}
    else e.loadExtra(argv[5],129,"apex_lowprec.spv");
    auto ref=cpuGemm(a,b,bias,m,n,k,split?6u:0u);
    std::vector<double> gpu,wall;
    for(U r=0;r<reps+2;++r){
        e.begin();e.poison(ic);if(split)e.poison(scratch);e.barrier();e.startTime();
        if(split)e.splitGemm(ia,ib,scratch,ic,id,m,n,k,splits,6);
        else e.lowGemm(ia,ib,ic,m,n,k,fp8);
        e.endTime();e.barrier();auto t=e.submit(true);
        compare(e.download(ic),ref,.002,.0003,"extra_reference");
        if(r>=2){wall.push_back(t[0]);if(t[1]>0&&std::isfinite(t[1]))gpu.push_back(t[1]);}
    }
    bool g=gpu.size()==reps;double med=median(g?gpu:wall);req(med>0&&std::isfinite(med),"Invalid timing");
    std::cout<<"extra_mode="<<mode<<" timing_source="<<(g?"gpu":"submit")<<" median_ms="<<med
             <<" effective_GFLOPS="<<2.*m*n*k/(med*1e6)<<" packed_input_bytes="<<(rawA.size()+rawB.size())*4
             <<" native_low_precision_acceleration=0\n";
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
