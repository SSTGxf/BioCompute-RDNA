"""CPU PyTorch vs experimental Vulkan linear bridge; no biological data."""
import argparse
import copy
import sys
from pathlib import Path
import torch
import torch.nn as nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from biocompute import Backend,install_linear

p=argparse.ArgumentParser()
p.add_argument("library")
p.add_argument("shaders")
p.add_argument("--device",type=int,default=0)
p.add_argument("--biollm",type=Path,help="Local BioLLM checkout; use real BioGPT")
a=p.parse_args()
torch.set_num_threads(1)
torch.manual_seed(17)
if a.biollm:
    sys.path.insert(0,str(a.biollm.resolve()/"src"))
    from model import BioGPT
    model=BioGPT(vocab_size=23,block_size=8,n_layer=1,n_head=2,n_embd=8,dropout=0.)
else:
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_emb=nn.Embedding(23,8)
            self.proj=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,8))
            self.head=nn.Linear(8,23,bias=False)
            self.head.weight=self.token_emb.weight
        def forward(self,idx,targets):
            z=self.head(self.token_emb(idx)+self.proj(self.token_emb(idx)))
            return z,nn.functional.cross_entropy(z.reshape(-1,23),targets.reshape(-1))
    model=Tiny()
gpu=copy.deepcopy(model)
keys=list(gpu.state_dict())
ids={name:id(param) for name,param in gpu.named_parameters()}
idx=torch.randint(0,23,(2,5))
target=torch.randint(0,23,(2,5))
with Backend(a.library,a.shaders,a.device) as backend:
    replaced=install_linear(gpu,backend)
    assert replaced and list(gpu.state_dict())==keys
    assert gpu.head.weight is gpu.token_emb.weight
    assert ids=={name:id(param) for name,param in gpu.named_parameters()}
    optim_cpu=torch.optim.AdamW(model.parameters(),lr=.001)
    optim_gpu=torch.optim.AdamW(gpu.parameters(),lr=.001)
    for step in range(2):
        optim_cpu.zero_grad();optim_gpu.zero_grad()
        z1,l1=model(idx,target);z2,l2=gpu(idx,target)
        torch.testing.assert_close(z2,z1,atol=2e-5,rtol=2e-4)
        torch.testing.assert_close(l2,l1,atol=2e-5,rtol=2e-4)
        l1.backward();l2.backward()
        for (n,p1),(m,p2) in zip(model.named_parameters(),gpu.named_parameters()):
            assert n==m
            torch.testing.assert_close(p2.grad,p1.grad,atol=2e-5,rtol=2e-3,msg=n)
        optim_cpu.step();optim_gpu.step()
        for (n,p1),(m,p2) in zip(model.named_parameters(),gpu.named_parameters()):
            torch.testing.assert_close(p2,p1,atol=5e-5,rtol=2e-3,msg=n)
        print(f"step={step+1} cpu_loss={l1.item():.8f} vulkan_bridge_loss={l2.item():.8f}")
    print("Replaced:",replaced)
print("PyTorch bridge PASS", "actual BioGPT" if a.biollm else "synthetic tied-weight model")
