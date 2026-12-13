import pathlib
import struct
import subprocess
import sys
import tempfile
import math
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from biocompute_cli import Settings, train_command, generate_command, write_ids, read_ids

def main():
    exe=pathlib.Path(sys.argv[1]).resolve();build=pathlib.Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td);train=root/"train.u32";val=root/"val.u32"
        write_ids(train,[i%16 for i in range(64)]);write_ids(val,[(i*3)%16 for i in range(32)])
        s=Settings(build=str(build),batch=2,context=4,width=8,heads=2,layers=2,vocab=16,steps=3,
                   dropout=.1,lr=.001,min_lr=.0001,warmup=1,schedule=3,accumulation=2,
                   budget_mib=256,interval=0)
        def run(cmd):
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=120);print(p.stdout,p.stderr)
            assert p.returncode==0
            return p.stdout
        def train_to(name,resume=""):
            dest=root/name
            run(train_command(s,train,val,dest,root/"options.txt",resume=resume))
            return dest
        whole=train_to("whole.bin")
        s.recompute=True;recomputed=train_to("recompute.bin")
        def equal(a,b):
            x=a.read_bytes();y=b.read_bytes()
            assert x[:56]==y[:56] and len(x)==len(y)
            for (u,),(v,) in zip(struct.iter_unpack("<f",x[56:]),struct.iter_unpack("<f",y[56:])):
                assert math.isfinite(u) and abs(u-v)<2e-6+2e-5*abs(v),(u,v)
        equal(whole,recomputed)
        s.steps=1;first=train_to("first.bin");s.steps=3;resumed=train_to("resumed.bin",str(first));equal(whole,resumed)
        # stop sentinel must still produce a usable checkpoint
        stop=root/"stop";stop.touch();stopped=root/"stopped.bin"
        out=run(train_command(s,train,val,stopped,root/"options.txt",stop=stop))
        assert "stop_requested=1" in out and struct.unpack_from("<I",stopped.read_bytes(),40)[0]==1
        s.steps=1;s.accumulation=1;s.autotune=True
        out=run(train_command(s,train,val,root/"tuned.bin",root/"options.txt"))
        assert "runtime_tune=" in out
        s.autotune=False;s.mixed=True
        run(train_command(s,train,val,root/"mixed.bin",root/"options.txt"))
        prompt=root/"prompt.u32";write_ids(prompt,[1,2])
        out=root/"generated.u32";run(generate_command(s,whole,prompt,out,3,root/"options.txt"))
        assert len(read_ids(out))==3 and all(0<=i<16 for i in read_ids(out))
        print("Native integration PASS")
if __name__=="__main__":main()
