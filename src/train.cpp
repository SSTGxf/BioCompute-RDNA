#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
struct Param {
    size_t live,next,grad,state;
    Vec value,mom,var;
    Param(Engine& e,Vec v):value(std::move(v)),mom(value.size(),0),var(value.size(),0){
        live=e.floats(value.size());next=e.floats(value.size());grad=e.floats(value.size());state=e.floats(value.size()*2);
        e.upload(live,value);
    }
    void reset(Engine& e){e.zero(state);}
    void step(Engine& e,float lr,U t){U bits;std::memcpy(&bits,&lr,4);e.training(live,grad,next,state,U(value.size()),bits,t,5);e.barrier();}
    void cpuStep(const Vec& g,double lr,U t){
        for(size_t i=0;i<value.size();++i){
            mom[i]=float(.9*mom[i]+.1*g[i]);var[i]=float(.999*var[i]+.001*double(g[i])*g[i]);
            double mh=mom[i]/(1-std::pow(.9,double(t))),vh=var[i]/(1-std::pow(.999,double(t)));
            value[i]=float(value[i]*(1-lr*.01)-lr*mh/(std::sqrt(vh)+1e-8));
        }
    }
    void flip(){std::swap(live,next);}
};
static Vec trans(const Vec& a,U m,U n){Vec b(a.size());for(U i=0;i<m;++i)for(U j=0;j<n;++j)b[size_t(j)*m+i]=a[size_t(i)*n+j];return b;}
static Vec sumRows(const Vec& a,U m,U n){Vec v(n,0);for(U i=0;i<m;++i)for(U j=0;j<n;++j)v[j]+=a[size_t(i)*n+j];return v;}
static double mse(const Vec& p,const Vec& y){double l=0;for(size_t i=0;i<y.size();++i){double d=double(p[i])-y[i];l+=d*d;}return l/y.size();}
int main(int argc,char** argv){try{
    req(argc==4,"Usage: biocompute_train shader_dir device_index steps");
    U device=parse(argv[2],1024),steps=parse(argv[3],200);req(steps>=1,"steps must be positive");
    constexpr U M=13,K=3,H=7,N=2;constexpr float lr=.025f;
    Engine e;e.init(device,argv[1],4096);
    std::mt19937 rng(91);Vec x=randomVec(M*K,rng),target(M*N);
    for(U i=0;i<M;++i){target[i*N]=.6f*x[i*K]-.4f*x[i*K+1]+.2f;target[i*N+1]=-.2f*x[i*K]+.7f*x[i*K+2]-.1f;}
    auto init=[&](size_t n){auto a=randomVec(n,rng);for(auto& v:a)v*=.4f;return a;};
    Param w1(e,init(K*H)),b1(e,Vec(H,.15f)),w2(e,init(H*N)),b2(e,Vec(N,0));
    auto X=e.floats(M*K),Y=e.floats(M*N),Xt=e.floats(M*K),h=e.floats(M*H),p=e.floats(M*N),
         g=e.floats(M*N),ht=e.floats(M*H),w2t=e.floats(H*N),dh=e.floats(M*H),dz=e.floats(M*H);
    e.upload(X,x);e.upload(Y,target);e.begin();for(auto* q:{&w1,&b1,&w2,&b2})q->reset(e);
    e.training(X,X,Xt,X,M,K,0,0);e.barrier();e.submit();
    double first=0,last=0;
    for(U t=1;t<=steps;++t){
        auto hidden=cpuGemm(x,w1.value,b1.value,M,H,K,6);
        auto pred=cpuGemm(hidden,w2.value,b2.value,M,N,H,2);
        Vec gp(pred.size());for(size_t i=0;i<gp.size();++i)gp[i]=2.f*(pred[i]-target[i])/gp.size();
        auto gw2=cpuGemm(trans(hidden,M,H),gp,{},H,N,M,0);
        auto gh=cpuGemm(gp,trans(w2.value,H,N),{},M,H,N,0);
        for(size_t i=0;i<gh.size();++i)if(hidden[i]<=0)gh[i]=0;
        auto gw1=cpuGemm(trans(x,M,K),gh,{},K,H,M,0);
        auto gb1=sumRows(gh,M,H),gb2=sumRows(gp,M,N);
        // One submission: forward, backward and four AdamW updates.
        e.begin();e.startTime();
        e.gemm(X,w1.live,h,b1.live,M,H,K,6);e.barrier();
        e.gemm(h,w2.live,p,b2.live,M,N,H,2);e.barrier();
        e.training(p,Y,g,p,M*N,0,0,2);e.barrier();
        e.training(h,h,ht,h,M,H,0,0);e.barrier();
        e.training(w2.live,w2.live,w2t,w2.live,H,N,0,0);e.barrier();
        e.gemm(ht,g,w2.grad,b2.live,H,N,M,0);e.barrier();
        e.gemm(g,w2t,dh,b1.live,M,H,N,0);e.barrier();
        e.training(h,dh,dz,h,M*H,0,0,1);e.barrier();
        e.gemm(Xt,dz,w1.grad,b1.live,K,H,M,0);e.barrier();
        e.training(dz,dz,b1.grad,dz,M,H,0,3);e.barrier();
        e.training(g,g,b2.grad,g,M,N,0,3);e.barrier();
        for(auto* q:{&w1,&b1,&w2,&b2})q->step(e,lr,t);
        e.endTime();auto timing=e.submit(true);
        auto actual=e.download(p);
        compare(actual,pred,.0005,.001,"forward");
        compare(e.download(w1.grad),gw1,.0005,.002,"dW1");compare(e.download(w2.grad),gw2,.0005,.002,"dW2");
        compare(e.download(b1.grad),gb1,.0005,.002,"db1");compare(e.download(b2.grad),gb2,.0005,.002,"db2");
        w1.cpuStep(gw1,lr,t);w2.cpuStep(gw2,lr,t);b1.cpuStep(gb1,lr,t);b2.cpuStep(gb2,lr,t);
        for(auto* q:{&w1,&b1,&w2,&b2}){
            compare(e.download(q->next),q->value,.0005,.002,"AdamW parameter");
            Vec state=q->mom;state.insert(state.end(),q->var.begin(),q->var.end());
            compare(e.download(q->state),state,.00005,.002,"AdamW state");q->flip();
        }
        last=mse(actual,target);if(t==1)first=last;
        std::cout<<"step="<<t<<" mse="<<last<<" submit_ms="<<timing[0]<<" gpu_ms="<<timing[1]<<"\n";
    }
    e.begin();e.gemm(X,w1.live,h,b1.live,M,H,K,6);e.barrier();e.gemm(h,w2.live,p,b2.live,M,N,H,2);e.barrier();e.submit();
    last=mse(e.download(p),target);
    req(std::isfinite(last)&&last<first,"Training did not improve loss");
    if(steps>=40)req(last<.35*first,"Convergence gate failed");
    std::cout<<"initial_mse="<<first<<" final_mse="<<last<<" PASS\n";e.memoryReport();return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
