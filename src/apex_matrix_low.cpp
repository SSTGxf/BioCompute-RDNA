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
    req(argc==10,"Usage: biocompute_apex_matrix_low bf16|fp8 M N K shader_dir device_index wave tile_depth repeats");
    std::string mode=argv[1];req(mode=="bf16"||mode=="fp8","Invalid format");
    bool fp8=mode=="fp8";U format=fp8?2u:1u;
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024),device=parse(argv[6],1024);
    U wave=parse(argv[7],64),depth=parse(argv[8],32),reps=parse(argv[9],100);
    req(m&&n&&k&&m%16==0&&n%16==0&&(depth==16||depth==32)&&k%depth==0&&(wave==32||wave==64)&&reps>=3,"Invalid matrix shape");
    auto dir=std::filesystem::path(argv[5]);
    auto name="apex_matrix_low_f"+std::to_string(format)+"_d"+std::to_string(depth)+"_w"+std::to_string(wave)+".spv";
    req(std::filesystem::exists(dir/name),"Matrix path unavailable: low precision compiler");
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,dir,4*std::max({ac,bc,cc}),false,wave,true,format,depth);e.loadMatrix(dir,wave);
    std::mt19937 rng(42);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias(n,0);
    // Finite bounded grid with nonzero FP8 values in normal range.
    for(auto* v:{&av,&bv})for(float& x:*v)x=std::round(x*32)/32;
    Vec rawA=packed(av,fp8),rawB=packed(bv,fp8);
    auto a=e.floats(rawA.size()),b=e.floats(rawB.size()),c=e.floats(cc);
    e.upload(a,rawA);e.upload(b,rawB);
    const auto ref=cpuGemm(av,bv,bias,m,n,k,0);
    std::vector<double> gpu,wall;
    for(U r=0;r<reps+2;++r){
        e.begin();e.poison(c);e.barrier();e.startTime();e.matrixGemm(a,b,c,m,n,k);e.endTime();e.barrier();auto t=e.submit(true);
        compare(e.download(c),ref,.002,.0002,"native_low_matrix_reference");
        if(r>=2){wall.push_back(t[0]);if(t[1]>0&&std::isfinite(t[1]))gpu.push_back(t[1]);}
    }
    bool g=gpu.size()==reps;double med=median(g?gpu:wall);req(med>0&&std::isfinite(med),"Invalid timing");
    std::cout<<"matrix_experimental=1 matrix_format="<<mode<<" tile_depth="<<depth<<" wave="<<wave<<" timing_source="<<(g?"gpu":"submit")
             <<" median_ms="<<med<<" effective_GFLOPS="<<2.*m*n*k/(med*1e6)<<"\nPASS\n";return 0;
}catch(const std::exception& ex){std::string error=ex.what();if(error.rfind("Matrix path unavailable",0)==0||error=="Requested subgroup unsupported"){std::cout<<"SKIP: "<<error<<"\n";return 77;}std::cerr<<error<<"\n";return 1;}}
