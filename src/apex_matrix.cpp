#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
int main(int argc,char** argv){try{
    req(argc==8,"Usage: biocompute_apex_matrix M N K shader_dir device_index wave repeats");
    U m=parse(argv[1],1024),n=parse(argv[2],1024),k=parse(argv[3],1024),device=parse(argv[5],1024),wave=parse(argv[6],64),reps=parse(argv[7],100);
    req(m&&n&&k&&m%16==0&&n%16==0&&k%16==0&&(wave==32||wave==64)&&reps>=3,"Invalid matrix alignment/wave/repeats");
    auto dir=std::filesystem::path(argv[4]);
    req(std::filesystem::exists(dir/("apex_matrix_w"+std::to_string(wave)+".spv")),"Matrix path unavailable: shader compiler");
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,dir,4*std::max({ac,bc,cc}),false,wave,true);e.loadMatrix(dir,wave);
    std::mt19937 rng(42);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias(n,0);
    for(auto* v:{&av,&bv})for(auto& x:*v)x=std::round(x*1024)/1024;
    auto a=e.floats(ac),b=e.floats(bc),pa=e.floats(ac/2),pb=e.floats(bc/2),c=e.floats(cc);
    e.upload(a,av);e.upload(b,bv);e.begin();e.pack(a,pa,U(ac));e.pack(b,pb,U(bc));e.barrier();e.submit();
    const auto ref=cpuGemm(av,bv,bias,m,n,k,0);
    std::vector<double> gpu,wall;
    for(U i=0;i<reps+2;++i){e.begin();e.poison(c);e.barrier();e.startTime();e.matrixGemm(pa,pb,c,m,n,k);e.endTime();e.barrier();auto t=e.submit(true);
        compare(e.download(c),ref,.002,.0002,"matrix_reference");
        if(i>=2){wall.push_back(t[0]);if(t[1]>0&&std::isfinite(t[1]))gpu.push_back(t[1]);}}
    bool g=gpu.size()==reps;double med=median(g?gpu:wall);req(med>0&&std::isfinite(med),"Invalid timing");
    std::cout<<"matrix_experimental=1 wave="<<wave<<" timing_source="<<(g?"gpu":"submit")<<" median_ms="<<med<<" effective_GFLOPS="<<2.*m*n*k/(med*1e6)<<"\nPASS\n";
    return 0;
}catch(const std::exception& ex){std::string error=ex.what();if(error.rfind("Matrix path unavailable",0)==0||error=="Requested subgroup unsupported"){std::cout<<"SKIP: "<<error<<"\n";return 77;}std::cerr<<error<<"\n";return 1;}}
