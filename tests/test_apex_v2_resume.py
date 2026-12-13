import pathlib
import struct
import subprocess
import sys
import tempfile

def main():
    exe=pathlib.Path(sys.argv[1]).resolve()
    shaders=pathlib.Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as root:
        root=pathlib.Path(root)
        train=root/"train.u32";val=root/"val.u32"
        train.write_bytes(struct.pack("<64I",*(i%16 for i in range(64))))
        val.write_bytes(struct.pack("<32I",*((i*3)%16 for i in range(32))))
        def run(steps,out,resume=None,ok=True):
            cmd=[str(exe),"2","4","8","2","2","16",str(steps),str(shaders),"0",".1",".001",
                 "--corpus",str(train),str(val),str(out)]
            if resume:cmd.append(str(resume))
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
            print(p.stdout,p.stderr)
            assert (p.returncode==0)==ok
            if ok:assert "validation_loss=" in p.stdout and out.is_file()
        a=root/"a.bin";b=root/"b.bin";c=root/"c.bin"
        run(1,a);run(3,b,a);run(3,c)
        # Exact resume can differ by floating point scheduling on other drivers.
        # Compare every weight and moment with a conservative numerical bound.
        x=b.read_bytes();y=c.read_bytes()
        assert x[:56]==y[:56] and len(x)==len(y)
        for (u,),(v,) in zip(struct.iter_unpack("<f",x[56:]),struct.iter_unpack("<f",y[56:])):
            assert abs(u-v)<=1e-6+1e-5*abs(v)
        train.write_bytes(struct.pack("<64I",*((i+1)%16 for i in range(64))))
        run(4,root/"bad.bin",b,False)
        assert not (root/"bad.bin").exists()
    print("Apex Tech V2 resume PASS")
if __name__=="__main__":main()
