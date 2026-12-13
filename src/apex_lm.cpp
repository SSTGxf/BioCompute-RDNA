#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
struct Weight{
    size_t live,next,grad,state;
    Vec cpu;
    Weight(Engine& e,Vec x):cpu(std::move(x)){
        live=e.floats(cpu.size());next=e.floats(cpu.size());grad=e.floats(cpu.size());state=e.floats(cpu.size()*2);
        e.upload(live,cpu);
    }
};
static Vec transpose(const Vec& a,U m,U n){
    Vec t(a.size());for(U i=0;i<m;++i)for(U j=0;j<n;++j)t[size_t(j)*m+i]=a[size_t(i)*n+j];return t;
}
static double loss(const Vec& a,const Vec& b,U vocab){
    double v=0;
    for(size_t r=0;r<b.size();++r){
        double mx=-1e30,sum=0;for(U j=0;j<vocab;++j)mx=std::max(mx,double(a[r*vocab+j]));
        for(U j=0;j<vocab;++j)sum+=std::exp(double(a[r*vocab+j])-mx);
        v+=mx+std::log(sum)-a[r*vocab+U(b[r])];
    }
    return v/b.size();
}
int main(int argc,char** argv){try{
    req(argc==5,"Usage: biocompute_apex_lm sequence width shader_dir device_index");
    U S=parse(argv[1],16),D=parse(argv[2],16),device=parse(argv[4],1024);
    req(S>=2&&D>=2,"Invalid transformer shape");
    U H=2*D;constexpr U Vocab=8,steps=20;constexpr float lr=.01f;
    Engine e;e.init(device,argv[3],4*std::max({S*S,S*H,D*H,S*Vocab,D*Vocab}),true);
    e.loadExtra(argv[3],130,"apex_back.spv");e.loadExtra(argv[3],131,"apex_token.spv");e.setArena(true);e.setDescriptorReuse(true);
    std::mt19937 rng(42);
    Vec tokens(S),target(S);for(U i=0;i<S;++i){tokens[i]=float(i%Vocab);target[i]=float((i+1)%Vocab);}
    auto init=[&](U count,U fan){auto w=randomVec(count,rng);for(float& z:w)z*=.5f/std::sqrt(float(fan));return w;};
    Weight wq(e,init(D*D,D)),wk(e,init(D*D,D)),wv(e,init(D*D,D)),wo(e,init(D*D,D)),
           w1(e,init(D*H,D)),w2(e,init(H*D,H)),
           embedding(e,init(Vocab*D,D)),position(e,init(S*D,D)),head(e,init(D*Vocab,D));
    std::array<Weight*,9> weights{&wq,&wk,&wv,&wo,&w1,&w2,&embedding,&position,&head};
    auto linear=[](const Vec& a,const Vec& b,U m,U n,U k){return cpuGemm(a,b,{},m,n,k,0);};
    auto cpuForward=[&](){
        Vec x(S*D);for(U i=0;i<S;++i)for(U j=0;j<D;++j)x[i*D+j]=embedding.cpu[U(tokens[i])*D+j]+position.cpu[i*D+j];
        auto xn=cpuNeural(x,x,S,D,1);
        auto q=linear(xn,wq.cpu,S,D,D),k=linear(xn,wk.cpu,S,D,D),v=linear(xn,wv.cpu,S,D,D);
        auto score=linear(q,transpose(k,S,D),S,S,D);
        Vec prob(S*S,0);
        for(U i=0;i<S;++i){
            double mx=-1e30,sum=0;for(U j=0;j<=i;++j)mx=std::max(mx,double(score[i*S+j])/std::sqrt(double(D)));
            for(U j=0;j<=i;++j)sum+=std::exp(double(score[i*S+j])/std::sqrt(double(D))-mx);
            for(U j=0;j<=i;++j)prob[i*S+j]=float(std::exp(double(score[i*S+j])/std::sqrt(double(D))-mx)/sum);
        }
        auto ctx=linear(prob,v,S,D,S),o=linear(ctx,wo.cpu,S,D,D);
        auto r=cpuNeural(x,o,S,D,3),rn=cpuNeural(r,r,S,D,1);
        auto z=linear(rn,w1.cpu,S,H,D),h=cpuNeural(z,z,S,H,2),f=linear(h,w2.cpu,S,D,H);
        return linear(cpuNeural(r,f,S,D,3),head.cpu,S,Vocab,D);
    };
    auto X=e.floats(S*D),Y=e.floats(S),T=e.floats(S),XN=e.floats(S*D),XNt=e.floats(S*D);
    auto Q=e.floats(S*D),K=e.floats(S*D),V=e.floats(S*D),Kt=e.floats(S*D);
    auto score=e.floats(S*S),P=e.floats(S*S),Pt=e.floats(S*S),ctx=e.floats(S*D),ctxt=e.floats(S*D);
    auto O=e.floats(S*D),R=e.floats(S*D),RN=e.floats(S*D),RNt=e.floats(S*D);
    auto Z=e.floats(S*H),A=e.floats(S*H),At=e.floats(S*H),F=e.floats(S*D),out=e.floats(S*D);
    auto G=e.floats(S*D),W2t=e.floats(H*D),GA=e.floats(S*H),GZ=e.floats(S*H),W1t=e.floats(D*H),
         GRN=e.floats(S*D),GRnorm=e.floats(S*D),GR=e.floats(S*D),WOt=e.floats(D*D),GC=e.floats(S*D),
         Vt=e.floats(S*D),GP=e.floats(S*S),GS=e.floats(S*S),GSt=e.floats(S*S),
         GQ=e.floats(S*D),GK=e.floats(S*D),GV=e.floats(S*D);
    auto logits=e.floats(S*Vocab),GL=e.floats(S*Vocab),outt=e.floats(S*D),headt=e.floats(D*Vocab);
    auto WQt=e.floats(D*D),WKt=e.floats(D*D),WVt=e.floats(D*D),GXQ=e.floats(S*D),GXK=e.floats(S*D),GXV=e.floats(S*D),GXsum=e.floats(S*D),GXnorm=e.floats(S*D),GXn=e.floats(S*D);
    e.upload(T,tokens);e.upload(Y,target);
    auto mm=[&](size_t a,size_t b,size_t c,U m,U n,U k){e.gemm(a,b,c,X,m,n,k,0);e.barrier();};
    auto tr=[&](size_t a,size_t c,U m,U n){e.training(a,a,c,a,m,n,0,0);e.barrier();};
    auto neu=[&](size_t a,size_t b,size_t c,U m,U n,U mode){e.neural(a,b,c,m,n,mode);e.barrier();};
    auto back=[&](size_t a,size_t b,size_t c,U m,U n,U k,U mode){e.backwardOp(a,b,c,m,n,k,mode);e.barrier();};
    e.begin();for(auto w:weights)e.zero(w->state);e.barrier();
    e.submit();
    auto forward=[&](){
        e.dispatch(131,{embedding.live,T,X,position.live},{S,D,Vocab,0},(S*D+63)/64);e.barrier();
        neu(X,X,XN,S,D,1);tr(XN,XNt,S,D);
        mm(XN,wq.live,Q,S,D,D);mm(XN,wk.live,K,S,D,D);mm(XN,wv.live,V,S,D,D);
        tr(K,Kt,S,D);mm(Q,Kt,score,S,S,D);back(score,score,P,S,S,D,0);
        mm(P,V,ctx,S,D,S);mm(ctx,wo.live,O,S,D,D);neu(X,O,R,S,D,3);
        neu(R,R,RN,S,D,1);mm(RN,w1.live,Z,S,H,D);neu(Z,Z,A,S,H,2);
        mm(A,w2.live,F,S,D,H);neu(R,F,out,S,D,3);mm(out,head.live,logits,S,Vocab,D);
    };
    auto backward=[&](){
        e.dispatch(131,{logits,Y,GL,logits},{S,Vocab,0,2},(S*Vocab+63)/64);e.barrier();
        tr(out,outt,S,D);mm(outt,GL,head.grad,D,Vocab,S);tr(head.live,headt,D,Vocab);mm(GL,headt,G,S,D,Vocab);
        tr(A,At,S,H);mm(At,G,w2.grad,H,D,S);tr(w2.live,W2t,H,D);mm(G,W2t,GA,S,H,D);
        back(Z,GA,GZ,S,H,0,3);tr(RN,RNt,S,D);mm(RNt,GZ,w1.grad,D,H,S);
        tr(w1.live,W1t,D,H);mm(GZ,W1t,GRN,S,D,H);back(R,GRN,GRnorm,S,D,0,2);
        neu(G,GRnorm,GR,S,D,3);tr(ctx,ctxt,S,D);mm(ctxt,GR,wo.grad,D,D,S);
        tr(wo.live,WOt,D,D);mm(GR,WOt,GC,S,D,D);
        tr(P,Pt,S,S);mm(Pt,GC,GV,S,D,S);tr(V,Vt,S,D);mm(GC,Vt,GP,S,S,D);
        back(P,GP,GS,S,S,D,1);mm(GS,K,GQ,S,D,S);tr(GS,GSt,S,S);mm(GSt,Q,GK,S,D,S);
        mm(XNt,GQ,wq.grad,D,D,S);mm(XNt,GK,wk.grad,D,D,S);mm(XNt,GV,wv.grad,D,D,S);
        tr(wq.live,WQt,D,D);tr(wk.live,WKt,D,D);tr(wv.live,WVt,D,D);
        mm(GQ,WQt,GXQ,S,D,D);mm(GK,WKt,GXK,S,D,D);mm(GV,WVt,GXV,S,D,D);
        neu(GXQ,GXK,GXsum,S,D,3);neu(GXsum,GXV,GXn,S,D,3);back(X,GXn,GXnorm,S,D,0,2);
        neu(GR,GXnorm,position.grad,S,D,3);
        e.dispatch(131,{position.grad,T,embedding.grad,position.grad},{S,D,Vocab,1},(Vocab*D+63)/64);e.barrier();
    };
    // Independent finite-difference gradient oracle, first step only.
    auto ref=cpuForward();double first=loss(ref,target,Vocab);
    e.begin();forward();backward();e.submit();
    compare(e.download(logits),ref,.003,.001,"lm_forward");
    for(auto w:weights){
        Vec gradient(w->cpu.size());
        for(size_t i=0;i<w->cpu.size();++i){
            float old=w->cpu[i],eps=.001f;w->cpu[i]=old+eps;double plus=loss(cpuForward(),target,Vocab);
            w->cpu[i]=old-eps;double minus=loss(cpuForward(),target,Vocab);w->cpu[i]=old;
            gradient[i]=float((plus-minus)/(2*eps));
        }
        compare(e.download(w->grad),gradient,.002,.015,"lm_finite_difference");
    }
    U lrBits;std::memcpy(&lrBits,&lr,4);
    auto start=std::chrono::steady_clock::now();
    // All activations, gradients, weights, AdamW state and fixed input/target remain resident.
    for(U t=1;t<=steps;++t){
        e.begin();forward();backward();
        for(auto w:weights){e.training(w->live,w->grad,w->next,w->state,U(w->cpu.size()),lrBits,t,5);e.barrier();}
        e.submit();for(auto w:weights)std::swap(w->live,w->next);
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    e.begin();forward();e.submit();
    auto actual=e.download(logits);
    for(auto w:weights)w->cpu=e.download(w->live);
    compare(actual,cpuForward(),.003,.001,"trained_lm_forward");
    double last=loss(actual,target,Vocab);req(std::isfinite(last)&&last<first,"Transformer convergence failed");
    std::cout<<"resident_token_lm=1 steps="<<steps<<" initial_cross_entropy="<<first<<" final_cross_entropy="<<last
             <<" training_wall_seconds="<<elapsed<<" steps_per_second="<<steps/elapsed<<"\n";
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
