#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
int main(int argc,char** argv){try{
    req(argc==6,"Usage: biocompute_apex_graph M width shader_dir device_index repeats");
    U m=parse(argv[1],1024),n=parse(argv[2],1024),device=parse(argv[4],1024),reps=parse(argv[5],1000);
    req(m&&n&&reps>=3,"Invalid graph shape or repeat count");
    size_t count=size_t(m)*n,weights=size_t(n)*n;
    Engine e;e.init(device,argv[3],4*std::max(count,weights),true);
    e.setDescriptorReuse(true);e.setArena(true);
    std::mt19937 rng(42);auto x=randomVec(count,rng),w=randomVec(weights,rng),v=randomVec(weights,rng),bias=randomVec(n,rng);
    // Small deterministic inputs prevent saturated softmax and unstable references.
    for(auto* a:{&w,&v})for(auto& z:*a)z/=std::sqrt(float(n));
    auto ix=e.floats(count),iw=e.floats(weights),iv=e.floats(weights),ib=e.floats(n);
    auto t0=e.floats(count),t1=e.floats(count),t2=e.floats(count),t3=e.floats(count),out=e.floats(count);
    e.uploadAsync(ix,x);e.uploadAsync(iw,w);e.uploadAsync(iv,v);e.uploadAsync(ib,bias);
    auto r0=cpuGemm(x,w,bias,m,n,n,2),r1=cpuNeural(r0,r0,m,n,2);
    auto r2=cpuGemm(r1,v,bias,m,n,n,2),r3=cpuNeural(r2,x,m,n,3),ref=cpuNeural(r3,r3,m,n,1);
    bool apex=n%4==0&&e.loadApex(argv[3],8,0);
    auto linear=[&](size_t a,size_t b,size_t c){
        if(apex)e.apexGemm(a,b,c,ib,m,n,n,2,8,0);
        else e.gemm(a,b,c,ib,m,n,n,2,false,0);
    };
    auto record=[&](){
        e.begin();e.poison(out);e.barrier();e.startTime();
        linear(ix,iw,t0);e.barrier();e.neural(t0,t0,t1,m,n,2);e.barrier();
        linear(t1,iv,t2);e.barrier();e.neural(t2,ix,t3,m,n,3);e.barrier();
        e.neural(t3,t3,out,m,n,1);e.endTime();e.barrier();
    };
    record();e.submit(true);compare(e.download(out),ref,.003,.0005,"graph_reference");
    std::vector<double> reRecord,replay;
    auto elapsed=[](auto start){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();};
    for(U j=0;j<reps;++j){auto start=std::chrono::steady_clock::now();record();e.submit(true);reRecord.push_back(elapsed(start));}
    compare(e.download(out),ref,.003,.0005,"graph_rerecord_reference");
    record();e.submit(true);
    for(U j=0;j<reps;++j){auto start=std::chrono::steady_clock::now();e.replay(true);replay.push_back(elapsed(start));}
    compare(e.download(out),ref,.003,.0005,"graph_replay_reference");
    std::cout<<"graph_ops=5 graph_apex="<<apex<<" repeats="<<reps<<" resident_input_bytes="<<(count+2*weights+n)*4
             <<" rerecord_median_ms="<<median(reRecord)<<" replay_median_ms="<<median(replay)
             <<" replay_speedup="<<median(reRecord)/median(replay)<<"\n";
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
