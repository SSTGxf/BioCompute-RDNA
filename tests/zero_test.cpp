#include "../src/zero_optimizer.hpp"
#include <iostream>
#include <fstream>
#include <chrono>
#include <array>
#include <string>
#include <limits>

static void check(bool ok,const char* message){
    if(!ok)throw std::runtime_error(message);
}
static void verify(const std::string& path){
    std::ifstream input(path,std::ios::binary),side(path+".fnv1a64");
    uint64_t hash=14695981039346656037ull,expected=0;
    check(input && (side>>std::hex>>expected),"Missing checkpoint or checksum");
    std::array<char,65536> buf;
    while(input.read(buf.data(),buf.size())||input.gcount()){
        for(std::streamsize i=0;i<input.gcount();++i)hash=(hash^static_cast<unsigned char>(buf[i]))*1099511628211ull;
    }
    check(input.eof()&&!input.bad()&&hash==expected,"Checkpoint digest mismatch");
}
static void compare(const std::string& left,const std::string& right){
    verify(left);verify(right);
    std::ifstream a(left,std::ios::binary),b(right,std::ios::binary);
    std::array<uint32_t,14> x{},y{};
    a.read(reinterpret_cast<char*>(x.data()),56);b.read(reinterpret_cast<char*>(y.data()),56);
    check(a&&b&&x==y&&x[0]==0x32435442u&&x[1]==1,"Mismatched FP32 checkpoint headers");
    double worst=0,delta=0,norm=0;
    uint64_t n=0;
    float u,v;
    while(a.read(reinterpret_cast<char*>(&u),4)){
        check(bool(b.read(reinterpret_cast<char*>(&v),4))&&std::isfinite(u)&&std::isfinite(v),"Invalid checkpoint values");
        double d=std::abs(double(u)-v);
        worst=std::max(worst,d);delta+=d*d;norm+=double(u)*u;++n;
    }
    check(n&&n%3==0&&a.eof()&&a.gcount()==0&&b.peek()==EOF,"Checkpoint length mismatch");
    double rms=std::sqrt(delta/std::max(norm,1e-30));
    std::cout<<"compared_floats="<<n<<" relative_l2="<<rms<<" max_abs="<<worst<<"\n";
    check(worst<=1e-4&&rms<=1e-4,"Optimizer equivalence failed");
}
int main(int argc,char** argv)try{
    if(argc==3&&std::string(argv[1])=="--verify")verify(argv[2]);
    else if(argc==4&&std::string(argv[1])=="--compare")compare(argv[2],argv[3]);
    else{
        check(argc==1,"Expected --verify FILE or --compare FILE FILE");
        zero::Optimizer ref(1,false),test(4);
        for(size_t n:{1,7,8,33,65537,262147}){
            std::vector<float> w(n,.25f),g(n),m(n*2);
            auto ws=w,ms=m;
            for(unsigned step=1;step<=12;++step){
                for(size_t i=0;i<n;++i)g[i]=(int((i+step)%37)-18)*.03f;
                zero::Step cfg(.001f,.01f,.75f,step);
                test.update(w,g,m,cfg);ref.update(ws,g,ms,cfg);
                for(size_t i=0;i<n;++i){
                    check(std::abs(w[i]-ws[i])<1e-6f,"AdamW weight mismatch");
                    check(std::abs(m[i]-ms[i])<1e-6f&&std::abs(m[n+i]-ms[n+i])<1e-6f,"AdamW state mismatch");
                }
            }
        }
        std::vector<float> w{1},g{2},m(2);
        test.update(w,g,m,zero::Step(.01f,.1f,.5f,1));
        check(std::abs(w[0]-.989f)<1e-6f&&m[0]==.1f&&m[1]==.05f,"Analytic AdamW");
        g[0]=std::numeric_limits<float>::infinity();
        bool rejected=false;
        try{test.update(w,g,m,zero::Step(.01f,0,1,2));}catch(const std::runtime_error&){rejected=true;}
        check(rejected,"Accepted infinity");
        std::cout<<"zero_backend="<<test.backend()<<" hardware_threads="<<std::thread::hardware_concurrency()<<"\n";
    }
    std::cout<<"PASS\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
