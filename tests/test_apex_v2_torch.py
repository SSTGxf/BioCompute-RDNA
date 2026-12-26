import pathlib
import subprocess
import sys
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import struct

class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.h=h
        self.ln1=nn.LayerNorm(d);self.attn=nn.ModuleDict({
            "query":nn.Linear(d,d,bias=False),"key":nn.Linear(d,d,bias=False),
            "value":nn.Linear(d,d,bias=False),"proj":nn.Linear(d,d)})
        self.ln2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        b,t,d=x.shape;z=self.ln1(x)
        q,k,v=[self.attn[n](z).reshape(b,t,self.h,d//self.h).transpose(1,2)
               for n in ("query","key","value")]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.attn["proj"](a.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(self.ln2(x))

class Model(nn.Module):
    def __init__(self,t,d,h,l,v):
        super().__init__()
        self.token_emb=nn.Embedding(v,d);self.pos_emb=nn.Embedding(t,d)
        self.blocks=nn.Sequential(*[Block(d,h) for _ in range(l)])
        self.ln_f=nn.LayerNorm(d)
    def forward(self,x):
        z=self.token_emb(x)+self.pos_emb(torch.arange(x.shape[1]))
        return F.linear(self.ln_f(self.blocks(z)),self.token_emb.weight)

def run(exe,shader,b,t,d,h,l,v,steps,options=None):
    torch.manual_seed(17);model=Model(t,d,h,l,v)
    params=list(model.named_parameters())
    x=torch.arange(b*t).reshape(b,t)%v;y=(x+1)%v
    def pack(tensor):
        a=tensor.detach().contiguous().reshape(-1).tolist()
        return struct.pack("<"+"f"*len(a),*a)
    with tempfile.TemporaryDirectory() as tmp:
        inp=pathlib.Path(tmp)/"weights.bin";out=pathlib.Path(tmp)/"evidence.bin"
        inp.write_bytes(b"".join(pack(p) for _,p in params))
        extra=[]
        if options:
            opt=pathlib.Path(tmp)/"options.txt";opt.write_text(options);extra=["--options",str(opt)]
        process=subprocess.run([str(exe),*map(str,(b,t,d,h,l,v,steps)),str(shader),"0","0",".001",str(inp),str(out),*extra],capture_output=True,text=True,timeout=120)
        print(process.stdout,process.stderr,flush=True)
        if process.returncode:raise RuntimeError("Vulkan training failed")
        data=out.read_bytes();offset=0
        def read(shape):
            nonlocal offset
            n=1
            for s in shape:n*=s
            a=torch.tensor(struct.unpack_from("<"+"f"*n,data,offset)).reshape(shape)
            offset+=n*4
            return a
        opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95))
        for i in range(steps):
            opt.zero_grad();logits=model(x);loss=F.cross_entropy(logits.reshape(-1,v),y.reshape(-1));loss.backward()
            if i==0:
                torch.testing.assert_close(read(logits.shape),logits.detach(),atol=2e-4,rtol=2e-3)
                for name,p in params:
                    torch.testing.assert_close(read(p.shape),p.grad,atol=3e-4,rtol=3e-3,msg=name)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        for name,p in params:
            torch.testing.assert_close(read(p.shape),p.detach(),atol=2e-4,rtol=2e-3,msg=name)
        assert offset==len(data)
    print("Apex Tech PyTorch parity PASS",b,t,d,h,l,v,steps,"options:",(options or "default").replace("\n"," "))

if __name__=="__main__":
    torch.set_num_threads(1)
    exe=pathlib.Path(sys.argv[1]).resolve();shader=pathlib.Path(sys.argv[2]).resolve()
    run(exe,shader,2,4,8,2,2,16,3)
    run(exe,shader,2,3,6,3,2,13,2)
    # Apex V3: register-blocked GEMMs, whole-step graph and GPU-side clipping/AdamW.
    v3="fast_path=1\nv22=1\ndeep_v22=1\napex_v3=1\nwhole_step=1\ngraph_replay=1\n"
    run(exe,shader,2,4,8,2,2,16,3,v3)
    run(exe,shader,2,3,6,3,2,13,2,v3)
    # Apex V3.1 FP32: barrier elision on top of the V3 whole-step path.
    v31="fast_path=1\nv22=1\ndeep_v22=1\napex_v31=1\nwhole_step=1\ngraph_replay=1\n"
    run(exe,shader,2,4,8,2,2,16,3,v31)
