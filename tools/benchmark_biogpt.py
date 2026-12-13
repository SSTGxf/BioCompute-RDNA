"""Compare end-to-end CPU and experimental Vulkan-linear BioGPT training.
Synthetic tokens only. Fixed steps, matched initial weights, batches and AdamW.
Not a full-GPU or time-to-validation-loss benchmark.
"""
import argparse
import copy
import json
import pathlib
import sys
import time

from benchmark_rdna import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=pathlib.Path,required=True)
    p.add_argument("--shaders",type=pathlib.Path,required=True)
    p.add_argument("--biollm",type=pathlib.Path,required=True)
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--sequence",type=int,default=16)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    if (a.out.exists() or not 1<=a.steps<=200 or not 1<=a.warmup<=20
        or not 1<=a.batch<=8 or not 2<=a.sequence<=128 or not 8<=a.width<=256
        or a.width%4 or not 1<=a.layers<=4 or not 1<=a.threads<=32
        or a.batch*a.sequence>1024 or not 0<=a.device<=1024):
        p.error("Invalid bounded benchmark configuration or existing output")
    import torch
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"python"))
    from biocompute import Backend,install_linear
    sys.path.insert(0,str(a.biollm.resolve()/"src"))
    from model import BioGPT
    torch.set_num_threads(a.threads)
    torch.manual_seed(17)
    base=BioGPT(vocab_size=128,block_size=a.sequence,n_layer=a.layers,n_head=4,
                n_embd=a.width,dropout=0.)
    gen=torch.Generator().manual_seed(42)
    batches=[(torch.randint(0,128,(a.batch,a.sequence),generator=gen),
              torch.randint(0,128,(a.batch,a.sequence),generator=gen))
             for _ in range(a.steps+a.warmup)]
    def train(model):
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        times=[];losses=[]
        for i,(x,y) in enumerate(batches):
            start=time.perf_counter()
            opt.zero_grad();_,loss=model(x,y);loss.backward();opt.step()
            elapsed=time.perf_counter()-start
            value=float(loss.detach())
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            losses.append(value)
            if i>=a.warmup:times.append(elapsed)
        return {"measured_seconds":sum(times),"tokens_per_second":a.steps*a.batch*a.sequence/sum(times),
                "step_seconds":times,"losses":losses}
    cpu=copy.deepcopy(base);gpu=copy.deepcopy(base)
    # Do not count one-time model construction or backend installation in step throughput.
    cpu_result=train(cpu)
    with Backend(str(a.library.resolve()),str(a.shaders.resolve()),a.device) as backend:
        replaced=install_linear(gpu,backend)
        if not replaced:raise RuntimeError("No accelerated linear layers")
        bridge_result=train(gpu)
    parity=True;error=None
    try:
        torch.testing.assert_close(torch.tensor(bridge_result["losses"]),
                                   torch.tensor(cpu_result["losses"]),atol=5e-5,rtol=2e-3)
        for (n,x),(m,y) in zip(cpu.named_parameters(),gpu.named_parameters()):
            if n!=m:raise AssertionError("Parameter identity mismatch")
            torch.testing.assert_close(y,x,atol=1e-4,rtol=3e-3,msg=n)
    except AssertionError as exc:
        parity=False;error=str(exc)
    result={"version":"0.9.1","status":"pass" if parity else "parity_failed",
            "workload":"actual BioGPT architecture, synthetic tokens, CPU model with opt-in Vulkan linear bridge",
            "config":{k:str(v) if isinstance(v,pathlib.Path) else v for k,v in vars(a).items()},
            "torch_version":torch.__version__,"library_sha256":sha256(a.library),
            "model_source_sha256":sha256(a.biollm/"src"/"model.py"),
            "shader_sha256":{x.name:sha256(x) for x in sorted(a.shaders.glob("*.spv"))},
            "replaced_layers":replaced,"cpu":cpu_result,"bridge":bridge_result,
            "bridge_speedup":bridge_result["tokens_per_second"]/cpu_result["tokens_per_second"],
            "parity_error":error,
            "note":"Fixed-step synthetic throughput, not equivalent validation loss, full GPU training or T4 comparison."}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ("status","bridge_speedup","replaced_layers")},indent=2))
    return 0 if parity else 1

if __name__=="__main__":sys.exit(main())
