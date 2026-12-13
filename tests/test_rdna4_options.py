"""Fail closed on invalid matrix options; no claim of physical RDNA4 execution."""
import pathlib
import subprocess
import sys
import tempfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from biocompute_cli import Settings

def main():
    exe,shaders=map(lambda p:pathlib.Path(p).resolve(),sys.argv[1:3])
    for kw in (dict(rdna4=True),dict(matrix=True),dict(fast_path=True,rdna4=True,matrix=True),
               dict(fast_path=True,rdna4=True,mixed=True,matrix=True,native_half=True),dict(matrix_wave=16)):
        try:Settings(**kw).validate()
        except ValueError:pass
        else:raise AssertionError(kw)
    Settings(fast_path=True,rdna4=True,mixed=True,matrix=True).validate()
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td)
        # Native option parsing independently rejects matrix without matching profile.
        train=root/"train.bin";val=root/"val.bin"
        train.write_bytes(bytes(64));val.write_bytes(bytes(32))
        opts=root/"options.txt";opts.write_text("matrix=1\n")
        cmd=[str(exe),"2","4","8","2","2","16","1",str(shaders),"0","0",".001",
             "--corpus",str(train),str(val),str(root/"out.bin"),"--options",str(opts)]
        res=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
        assert res.returncode!=0 and "Invalid options" in res.stderr,res
    print("RDNA4 option gating PASS")
if __name__=="__main__":main()
