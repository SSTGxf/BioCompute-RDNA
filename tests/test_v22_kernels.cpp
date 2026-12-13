#define BIOCOMPUTE_NO_MAIN
#include "../src/engine.cpp"
int main(int argc,char** argv){try{
 req(argc==2,"Shader path");std::filesystem::path dir=argv[1];Engine e;e.init(0,dir,1024*1024,true);e.setDescriptorReuse(true);
 if(!e.supportsV22Gemm()){std::cout<<"SKIP: device limits\n";return 0;}
 e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,144,"apex_v22_gemm32x64.spv");e.loadExtra(dir,145,"apex_v22_gemm64x64.spv");e.loadExtra(dir,150,"apex_v22_gemm_split.spv");e.loadExtra(dir,151,"apex_v22_split_reduce.spv");bool ping=e.supportsV22Ping();if(ping)e.loadExtra(dir,149,"apex_v22_gemm_ping.spv");
 constexpr U M=36,N=68,K=84;auto a=e.floats(M*K),b=e.floats(K*N),c=e.floats(M*N),bias=e.floats(N),scratch=e.floats(4*M*N);Vec av(M*K),bv(K*N),dv(N);
 for(size_t i=0;i<av.size();++i)av[i]=float(int(i%17)-8)/32;for(size_t i=0;i<bv.size();++i)bv[i]=float(int(i%19)-9)/32;for(size_t i=0;i<dv.size();++i)dv[i]=float(int(i%7)-3)/32;
 e.upload(a,av);e.upload(b,bv);e.upload(bias,dv);
 for(U flags=0;flags<8;++flags){e.begin();e.v2Gemm(a,b,c,bias,M,N,K,flags,false);e.barrier();e.submit();auto ref=e.download(c);
  for(U id:{144u,145u,149u,150u}){if(id==149&&!ping)continue;e.begin();e.poison(c);e.barrier();if(id==150){e.poison(scratch);e.barrier();e.dispatch(150,{a,b,scratch,bias},{M,N,K,flags&3},(N+63)/64,4*((M+31)/32));e.barrier();e.dispatch(151,{scratch,a,c,bias},{M,N,0,flags},e.v2Groups(M*N));}else e.dispatch(id,{a,b,c,bias},{M,N,K,flags},(N+63)/64,id==145?(M+63)/64:(M+31)/32);e.barrier();e.submit();auto got=e.download(c);for(size_t i=0;i<got.size();++i)req(std::isfinite(got[i])&&std::abs(got[i]-ref[i])<.0001f,"V2.2 GEMM candidate mismatch");}
 }
 std::cout<<"PASS all layouts, bias and ragged tiles\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
