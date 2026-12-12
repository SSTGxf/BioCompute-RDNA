#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
#include <memory>
#if defined(_WIN32)
#define BC_EXPORT extern "C" __declspec(dllexport)
#else
#define BC_EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace {
thread_local std::string error;
struct Linear {
    Engine e;
    U m,n,k;
    size_t x,w,b,y,g,wt,xt,dx,dw,db;
    Linear(U M,U N,U K,U device,const char* shaders):m(M),n(N),k(K){
        req(m&&n&&k&&m<=8192&&n<=8192&&k<=8192,"Linear dimensions outside 1..8192");
        uint64_t a=uint64_t(m)*k,z=uint64_t(n)*k,c=uint64_t(m)*n;
        req(std::max({a,z,c})<=16ull*1024*1024,"Linear tensor exceeds 64 MiB");
        req(shaders!=nullptr,"Missing shader directory");
        e.init(device,shaders,4*std::max({a,z,c,uint64_t(n)}));
        x=e.floats(a);w=e.floats(z);b=e.floats(n);y=e.floats(c);g=e.floats(c);
        wt=e.floats(z);xt=e.floats(a);dx=e.floats(a);dw=e.floats(z);db=e.floats(n);
    }
    void put(size_t id,const float* src,size_t count){req(src,"Null input");Vec v(src,src+count);req(std::all_of(v.begin(),v.end(),[](float f){return std::isfinite(f);}),"Nonfinite input");e.upload(id,v);}
    void get(size_t id,float* dst){req(dst,"Null output");auto v=e.download(id);req(std::all_of(v.begin(),v.end(),[](float f){return std::isfinite(f);}),"Nonfinite output");std::copy(v.begin(),v.end(),dst);}
    void forward(const float* X,const float* W,const float* B,float* Y){
        put(x,X,size_t(m)*k);put(w,W,size_t(n)*k);if(B)put(b,B,n);
        e.begin();e.poison(wt);e.poison(y);e.barrier();e.training(w,w,wt,w,n,k,0,0);e.barrier();
        e.gemm(x,wt,y,b,m,n,k,B?2:0);e.barrier();e.submit();get(y,Y);
    }
    void backward(const float* X,const float* W,const float* G,float* DX,float* DW,float* DB){
        put(x,X,size_t(m)*k);put(w,W,size_t(n)*k);put(g,G,size_t(m)*n);
        e.begin();e.poison(y);e.poison(dx);e.poison(dw);e.poison(db);e.barrier();e.training(g,g,y,g,m,n,0,0);e.barrier();
        // dX = dY W, dW = dY^T X, db = sum(dY, rows).
        e.gemm(g,w,dx,b,m,k,n,0);e.barrier();
        e.gemm(y,x,dw,b,n,k,m,0);e.barrier();
        e.training(g,g,db,g,m,n,0,3);e.barrier();e.submit();
        get(dx,DX);get(dw,DW);if(DB)get(db,DB);
    }
};
template<class F> int guarded(F f){try{error.clear();f();return 0;}catch(const std::exception& e){error=e.what();return 1;}catch(...){error="Unknown native exception";return 1;}}
}
BC_EXPORT const char* bc_error(){return error.c_str();}
BC_EXPORT void* bc_create(U m,U n,U k,U device,const char* shaders){
    Linear* p=nullptr;guarded([&]{p=new Linear(m,n,k,device,shaders);});return p;
}
BC_EXPORT void bc_destroy(void* ctx){delete static_cast<Linear*>(ctx);}
BC_EXPORT int bc_forward(void* ctx,const float* x,const float* w,const float* b,float* y){
    return guarded([&]{req(ctx,"Null context");static_cast<Linear*>(ctx)->forward(x,w,b,y);});
}
BC_EXPORT int bc_backward(void* ctx,const float* x,const float* w,const float* g,float* dx,float* dw,float* db){
    return guarded([&]{req(ctx,"Null context");static_cast<Linear*>(ctx)->backward(x,w,g,dx,dw,db);});
}
