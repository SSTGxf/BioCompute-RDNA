#define BIOCOMPUTE_NO_MAIN
#include "engine.cpp"
struct Param {
    size_t w,next,g,state; U count; std::string name;
};
struct Layer {
    size_t q,k,v,proj,pb,w1,b1,w2,b2,g1,bn1,g2,bn2;
    size_t x,n1,a1,Q,K,V,P,PD,C,R,n2,a2,Z,H,out;
};
struct Runtime {
    Engine e; U B,T,D,A,L,V,R,H,P; float drop,lr; size_t dummy;
    std::vector<Param> params; std::vector<Layer> layers;
    size_t emb,pos,fg,fb,X,N,F,logits,losses,tokens,targets;
    size_t scores,tmp,project,ff,dx0,dx1,dy,dz,dh,dn,dr,go,dc,dq,dk,dv,dp,ddp,ds,s1,s2,dhead,dembed,norms,clip,scaled;
    U seed=42;
    std::mt19937 rng{42};
    size_t tensor(size_t n){return e.floats(n);}
    size_t weight(const std::string& name,U n,bool ones=false,bool zero=false){
        Param p{tensor(n),tensor(n),tensor(n),tensor(size_t(n)*2),n,name};
        Vec data(n,ones?1.f:0.f);
        if(!ones&&!zero){std::normal_distribution<float> dist(0,.02f);for(auto& x:data)x=dist(rng);}
        e.upload(p.w,data);params.push_back(p);return params.size()-1;
    }
    size_t w(size_t i){return params.at(i).w;}
    size_t g(size_t i){return params.at(i).g;}
    void op(U mode,size_t a,size_t b,size_t c,size_t d,U m,U n,U k,U groups){
        e.dispatch(133,{a,b,c,d},{m,n,k,mode},groups);e.barrier();
    }
    void mm(size_t a,size_t b,size_t c,U m,U n,U k,U flags=0,size_t bias=0){
        e.v2Gemm(a,b,c,(flags&4)?bias:dummy,m,n,k,flags);e.barrier();
    }
    void norm(size_t a,size_t n,size_t out,size_t gamma,size_t beta){
        e.neural(a,a,n,R,D,1);e.barrier();op(0,n,w(gamma),out,w(beta),R,D,0,R);
    }
    void normBack(size_t a,size_t n,size_t grad,size_t out,size_t gamma,size_t beta){
        op(2,n,grad,g(gamma),dummy,R,D,0,(D+63)/64);
        e.training(grad,dummy,g(beta),dummy,R,D,0,3);e.barrier();
        op(1,a,grad,out,w(gamma),R,D,0,R);
    }
    void add(size_t a,size_t b,size_t c,U rows,U width){e.neural(a,b,c,rows,width,3);e.barrier();}
    void copy(size_t a,size_t b){e.copy(a,b,e.v2BufferBytes(b));e.barrier();}
    void mask(size_t a,size_t c,U count,U s){
        if(drop==0){copy(a,c);return;}
        U bits;std::memcpy(&bits,&drop,4);
        op(5,a,dummy,c,dummy,count,bits,s,std::min<U>(4096,(count+63)/64));
    }
    U key(U step,U layer,U kind){return seed^((step+1)*0x9e3779b9u)^((layer+1)*0x85ebca6bu)^((kind+1)*0xc2b2ae35u);}
    void att(U mode,size_t a,size_t b,size_t c){e.v2Attention(a,b,c,B,T,D,A,mode);e.barrier();}
    void init(const std::filesystem::path& dir,U device,U b,U t,U d,U heads,U layersN,U vocab,float dropout,float rate){
        B=b;T=t;D=d;A=heads;L=layersN;V=vocab;R=B*T;H=4*D;P=B*A*T*T;drop=dropout;lr=rate;
        req(B&&T&&D&&A&&L&&V&&D%A==0&&R<=1024&&V>=2&&drop>=0&&drop<.5&&lr>0&&lr<=.1,"Invalid native shape/config");
        U largest=std::max({V*D,H*D,R*V,R*H,P});e.init(device,dir,uint64_t(largest)*8,true);
        e.loadExtra(dir,132,"apex_v2_gemm.spv");e.loadExtra(dir,133,"apex_v2_ops.spv");e.loadExtra(dir,134,"apex_v2_attention.spv");e.loadExtra(dir,135,"apex_v2_vector.spv");
        e.setArena(true);e.setDescriptorReuse(true);dummy=tensor(1);e.upload(dummy,Vec{0});
        emb=weight("token_emb.weight",V*D);pos=weight("pos_emb.weight",T*D);
        for(U i=0;i<L;++i){
            std::string n="blocks."+std::to_string(i)+".";Layer x{};
            x.g1=weight(n+"ln1.weight",D,true);x.bn1=weight(n+"ln1.bias",D,false,true);
            x.q=weight(n+"attn.query.weight",D*D);x.k=weight(n+"attn.key.weight",D*D);x.v=weight(n+"attn.value.weight",D*D);
            x.proj=weight(n+"attn.proj.weight",D*D);x.pb=weight(n+"attn.proj.bias",D,false,true);
            x.g2=weight(n+"ln2.weight",D,true);x.bn2=weight(n+"ln2.bias",D,false,true);
            x.w1=weight(n+"mlp.0.weight",H*D);x.b1=weight(n+"mlp.0.bias",H,false,true);
            x.w2=weight(n+"mlp.2.weight",D*H);x.b2=weight(n+"mlp.2.bias",D,false,true);
            x.x=tensor(R*D);x.n1=tensor(R*D);x.a1=tensor(R*D);x.Q=tensor(R*D);x.K=tensor(R*D);x.V=tensor(R*D);
            x.P=tensor(P);x.PD=tensor(P);x.C=tensor(R*D);x.R=tensor(R*D);x.n2=tensor(R*D);x.a2=tensor(R*D);
            x.Z=tensor(R*H);x.H=tensor(R*H);x.out=tensor(R*D);layers.push_back(x);
        }
        fg=weight("ln_f.weight",D,true);fb=weight("ln_f.bias",D,false,true);
        X=tensor(R*D);N=tensor(R*D);F=tensor(R*D);logits=tensor(R*V);losses=tensor(R);tokens=tensor(R);targets=tensor(R);
        scores=tensor(P);tmp=tensor(R*D);project=tensor(R*D);ff=tensor(R*D);
        dx0=tensor(R*D);dx1=tensor(R*D);dy=tensor(R*V);dz=tensor(R*H);dh=tensor(R*H);dn=tensor(R*D);dr=tensor(R*D);
        go=tensor(R*D);dc=tensor(R*D);dq=tensor(R*D);dk=tensor(R*D);dv=tensor(R*D);
        dp=tensor(P);ddp=tensor(P);ds=tensor(P);s1=tensor(R*D);s2=tensor(R*D);
        dhead=tensor(V*D);dembed=tensor(V*D);norms=tensor(params.size());clip=tensor(1);scaled=tensor(largest);
        e.begin();for(auto& p:params)e.zero(p.state);e.barrier();e.submit();
        uint64_t count=0;for(auto& p:params)count+=p.count;
        std::cout<<"native_v2=1 parameters="<<count<<" layers="<<L<<" heads="<<A<<" width="<<D<<" batch="<<B<<" context="<<T<<" vocab="<<V<<" dropout="<<drop<<"\n";
    }
    void batch(const Vec& x,const Vec& y){
        req(x.size()==R&&y.size()==R,"Batch shape");
        for(auto* a:{&x,&y})for(float v:*a)req(std::isfinite(v)&&v>=0&&v<V&&v==std::floor(v),"Invalid token");
        e.upload(tokens,x);e.upload(targets,y);
    }
    void forward(U step){
        e.begin();op(7,w(emb),tokens,X,w(pos),R,D,T,R);mask(X,layers[0].x,R*D,key(step,L,0));e.submit();
        for(U i=0;i<L;++i){
            auto& x=layers[i];e.begin();norm(x.x,x.n1,x.a1,x.g1,x.bn1);
            mm(x.a1,w(x.q),x.Q,R,D,D,2);mm(x.a1,w(x.k),x.K,R,D,D,2);mm(x.a1,w(x.v),x.V,R,D,D,2);
            att(0,x.Q,x.K,scores);att(1,scores,dummy,x.P);mask(x.P,x.PD,P,key(step,i,1));att(2,x.PD,x.V,x.C);
            mm(x.C,w(x.proj),project,R,D,D,6,w(x.pb));mask(project,tmp,R*D,key(step,i,2));add(x.x,tmp,x.R,R,D);
            norm(x.R,x.n2,x.a2,x.g2,x.bn2);mm(x.a2,w(x.w1),x.Z,R,H,D,6,w(x.b1));
            op(3,x.Z,dummy,x.H,dummy,R,H,0,R);mm(x.H,w(x.w2),ff,R,D,H,6,w(x.b2));
            mask(ff,tmp,R*D,key(step,i,3));add(x.R,tmp,x.out,R,D);
            if(i+1<L)copy(x.out,layers[i+1].x);e.submit();
        }
        e.begin();norm(layers.back().out,N,F,fg,fb);mm(F,w(emb),logits,R,V,D,2);
        op(6,logits,targets,dy,losses,R,V,0,R);e.submit();
    }
    void biasGrad(size_t grad,size_t param,U width){e.training(grad,dummy,g(param),dummy,R,width,0,3);e.barrier();}
    void backward(U step){
        e.begin();mm(dy,F,dhead,V,D,R,1);mm(dy,w(emb),dn,R,D,V);
        normBack(layers.back().out,N,dn,dx0,fg,fb);e.submit();
        size_t upstream=dx0,downstream=dx1;
        for(U j=L;j>0;--j){
            U i=j-1;auto& x=layers[i];e.begin();
            mask(upstream,go,R*D,key(step,i,3));mm(go,x.H,g(x.w2),D,H,R,1);biasGrad(go,x.b2,D);
            mm(go,w(x.w2),dh,R,H,D);op(4,x.Z,dh,dz,dummy,R,H,0,R);
            mm(dz,x.a2,g(x.w1),H,D,R,1);biasGrad(dz,x.b1,H);mm(dz,w(x.w1),dn,R,D,H);
            normBack(x.R,x.n2,dn,tmp,x.g2,x.bn2);add(upstream,tmp,dr,R,D);
            mask(dr,go,R*D,key(step,i,2));mm(go,x.C,g(x.proj),D,D,R,1);biasGrad(go,x.pb,D);mm(go,w(x.proj),dc,R,D,D);
            att(4,x.PD,dc,dv);att(3,dc,x.V,ddp);mask(ddp,dp,P,key(step,i,1));att(5,x.P,dp,ds);
            att(6,ds,x.K,dq);att(7,ds,x.Q,dk);
            mm(dq,x.a1,g(x.q),D,D,R,1);mm(dk,x.a1,g(x.k),D,D,R,1);mm(dv,x.a1,g(x.v),D,D,R,1);
            mm(dq,w(x.q),s1,R,D,D);mm(dk,w(x.k),s2,R,D,D);add(s1,s2,tmp,R,D);
            mm(dv,w(x.v),s1,R,D,D);add(tmp,s1,dn,R,D);
            normBack(x.x,x.n1,dn,tmp,x.g1,x.bn1);add(dr,tmp,downstream,R,D);
            e.submit();std::swap(upstream,downstream);
        }
        e.begin();mask(upstream,tmp,R*D,key(step,L,0));op(8,tmp,tokens,dembed,dummy,R,D,V,V);
        add(dembed,dhead,g(emb),V,D);op(9,tmp,dummy,g(pos),dummy,R,D,T,T);e.submit();
    }
    void update(U step){
        U rateBits,clipBits;float maxNorm=1.f;std::memcpy(&rateBits,&lr,4);std::memcpy(&clipBits,&maxNorm,4);
        e.begin();for(U i=0;i<params.size();++i)op(12,g(i),dummy,norms,dummy,params[i].count,0,i,1);
        op(13,norms,dummy,clip,dummy,U(params.size()),clipBits,0,1);e.submit();
        // One scalar guard prevents nonfinite gradients from corrupting optimizer state.
        auto coef=e.download(clip);req(coef.size()==1&&std::isfinite(coef[0])&&coef[0]>0,"Nonfinite gradient norm");
        // Reuse one scaled-gradient scratch buffer; each dependency is explicit.
        for(size_t start=0;start<params.size();start+=64){
            e.begin();size_t end=std::min(start+64,params.size());
            for(size_t i=start;i<end;++i){auto& p=params[i];
                op(14,p.g,clip,scaled,dummy,p.count,0,0,std::min<U>(4096,(p.count+63)/64));
                op(15,p.w,scaled,p.next,p.state,p.count,rateBits,step,std::min<U>(4096,(p.count+63)/64));
            }
            e.submit();for(size_t i=start;i<end;++i)std::swap(params[i].w,params[i].next);
        }
    }
    double readLoss(){auto a=e.download(losses);double s=0;for(float v:a){req(std::isfinite(v),"Nonfinite loss");s+=v;}return s/R;}
    void save(std::ostream& f,bool gradients=false){
        auto put=[&](size_t id){auto v=e.download(id);f.write(reinterpret_cast<const char*>(v.data()),v.size()*4);req(bool(f),"Write failed");};
        if(gradients){put(logits);for(auto& p:params)put(p.g);}
        else for(auto& p:params)put(p.w);
    }
    void checkpoint(const std::filesystem::path& path,U step,uint64_t dataKey){
        req(!std::filesystem::exists(path),"Checkpoint exists");
        auto temp=path;temp+=".partial";req(!std::filesystem::exists(temp),"Partial checkpoint exists");
        std::ofstream f(temp,std::ios::binary);req(bool(f),"Checkpoint open");
        auto put=[&](const void* a,size_t n){f.write(static_cast<const char*>(a),n);req(bool(f),"Checkpoint write");};
        U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&lr,4);
        std::array<U,12> header{0x32435442u,1,B,T,D,A,L,V,db,lb,step,U(params.size())};
        put(header.data(),header.size()*4);put(&dataKey,8);
        for(auto& p:params)for(auto id:{p.w,p.state}){auto v=e.download(id);for(float x:v)req(std::isfinite(x),"Nonfinite checkpoint");put(v.data(),v.size()*4);}
        f.close();req(bool(f),"Checkpoint close");std::filesystem::rename(temp,path);
    }
    U restore(const std::filesystem::path& path,uint64_t dataKey){
        std::ifstream f(path,std::ios::binary);req(bool(f),"Checkpoint open");
        auto get=[&](void* a,size_t n){f.read(static_cast<char*>(a),n);req(bool(f),"Checkpoint truncated");};
        std::array<U,12> h{};get(h.data(),h.size()*4);uint64_t key;get(&key,8);
        U db,lb;std::memcpy(&db,&drop,4);std::memcpy(&lb,&lr,4);
        req(h[0]==0x32435442u&&h[1]==1&&h[2]==B&&h[3]==T&&h[4]==D&&h[5]==A&&h[6]==L&&h[7]==V&&h[8]==db&&h[9]==lb&&h[11]==params.size()&&key==dataKey,"Checkpoint configuration or corpus mismatch");
        for(auto& p:params)for(auto id:{p.w,p.state}){
            Vec a(e.v2BufferBytes(id)/4);get(a.data(),a.size()*4);for(float x:a)req(std::isfinite(x),"Nonfinite checkpoint");e.upload(id,a);
        }
        req(f.peek()==std::char_traits<char>::eof(),"Unexpected checkpoint data");return h[10];
    }
    void load(std::istream& f){
        for(auto& p:params){Vec a(p.count);f.read(reinterpret_cast<char*>(a.data()),a.size()*4);req(bool(f),"Weight file truncated");for(float v:a)req(std::isfinite(v),"Nonfinite weight");e.upload(p.w,a);}
        req(f.peek()==std::char_traits<char>::eof(),"Unexpected weight data");
    }
};
static std::vector<U> corpus(const std::filesystem::path& path,U vocab,U context,uint64_t& hash){
    std::ifstream f(path,std::ios::binary|std::ios::ate);req(bool(f),"Corpus open");
    auto bytes=f.tellg();req(bytes>0&&bytes%4==0&&bytes<=uint64_t(512)*1024*1024,"Invalid corpus size");
    std::vector<U> data(size_t(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(data.data()),bytes);req(bool(f)&&data.size()>context,"Invalid corpus read");
    for(U x:data){req(x<vocab,"Corpus token outside vocabulary");hash^=x;hash*=1099511628211ull;}
    hash^=data.size();hash*=1099511628211ull;return data;
}
static void selectBatch(Runtime& r,const std::vector<U>& data,U seed){
    std::mt19937 rng(seed);std::uniform_int_distribution<size_t> pick(0,data.size()-r.T-1);
    Vec x(r.R),y(r.R);for(U b=0;b<r.B;b++){size_t offset=pick(rng);
        for(U t=0;t<r.T;t++){x[b*r.T+t]=float(data[offset+t]);y[b*r.T+t]=float(data[offset+t+1]);}}
    r.batch(x,y);
}
int main(int argc,char** argv){try{
    bool dataMode=(argc==16||argc==17)&&std::string(argv[12])=="--corpus";
    req(argc==12||argc==14||dataMode,"Usage: biocompute_apex_v2 B T D heads layers vocab steps shader_dir device dropout lr [weights.bin evidence.bin | --corpus train.u32 val.u32 checkpoint.bin [resume.bin]]");
    U B=parse(argv[1],8),T=parse(argv[2],128),D=parse(argv[3],640),A=parse(argv[4],32),L=parse(argv[5],10),V=parse(argv[6],8000),steps=parse(argv[7],100000),device=parse(argv[9],1024);
    size_t end=0;float dropout=std::stof(argv[10],&end);req(end==std::strlen(argv[10]),"Invalid dropout");float lr=std::stof(argv[11],&end);req(end==std::strlen(argv[11]),"Invalid LR");
    req(steps&&B&&T&&D&&A&&L&&V,"Positive config required");
    uint64_t dataKey=14695981039346656037ull;std::vector<U> train,val;
    if(dataMode){train=corpus(argv[13],V,T,dataKey);val=corpus(argv[14],V,T,dataKey);req(!std::filesystem::equivalent(argv[13],argv[14]),"Train and validation paths identical");req(!std::filesystem::exists(argv[15]),"Output exists");}
    Runtime r;r.init(argv[8],device,B,T,D,A,L,V,dropout,lr);
    U startStep=0;
    if(dataMode&&argc==17)startStep=r.restore(argv[16],dataKey);
    req(startStep<steps,"Resume step must precede target step");
    if(argc==14){std::ifstream f(argv[12],std::ios::binary);req(bool(f),"Cannot read weights");r.load(f);}
    if(!dataMode){Vec x(B*T),y(B*T);for(U i=0;i<B*T;++i){x[i]=float(i%V);y[i]=float((i+1)%V);}r.batch(x,y);}
    std::ofstream evidence;
    if(argc==14){req(!std::filesystem::exists(argv[13]),"Evidence already exists");evidence.open(argv[13],std::ios::binary);req(bool(evidence),"Cannot write evidence");}
    auto start=std::chrono::steady_clock::now();double initial=0;
    for(U step=startStep;step<steps;++step){
        if(dataMode)selectBatch(r,train,42u+step*0x9e3779b9u);
        r.forward(step);r.backward(step);
        double loss=r.readLoss();if(step==startStep){initial=loss;if(evidence.is_open())r.save(evidence,true);}
        r.update(step+1);std::cout<<"step="<<step+1<<" loss="<<loss<<std::endl;
    }
    r.forward(steps);double last=r.readLoss();
    if(evidence.is_open())r.save(evidence);
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"initial_loss="<<initial<<" final_loss="<<last<<" training_wall_seconds_including_validation="<<elapsed<<"\n";
    if(dataMode){
        r.drop=0;double mean=0;for(U i=0;i<4;++i){selectBatch(r,val,713u+i);r.forward(i);mean+=r.readLoss();}r.drop=dropout;
        std::cout<<"validation_loss="<<mean/4<<" validation_batches=4\n";r.checkpoint(argv[15],steps,dataKey);
    }
    r.e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
