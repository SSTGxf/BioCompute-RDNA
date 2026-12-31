"""Functional software Vulkan coverage of widened upload and profiling path."""
import pathlib
import struct
import subprocess
import sys
import tempfile

exe, build = map(lambda x: pathlib.Path(x).resolve(), sys.argv[1:3])
with tempfile.TemporaryDirectory() as tmp:
    d = pathlib.Path(tmp)
    for name, factor in (("train",1),("val",7)):
        (d/name).write_bytes(struct.pack("<512I", *(i*factor%64 for i in range(512))))
    def run(label, batch, options, success):
        opt = d/(label+".opts")
        opt.write_text(options)
        p = subprocess.run([str(exe),str(batch),"128","32","4","1","64","2",str(build),"0","0",".001",
                            "--corpus",str(d/"train"),str(d/"val"),str(d/(label+".bin")),
                            "--options",str(opt)],capture_output=True,text=True,timeout=240)
        log = p.stdout+p.stderr
        assert (p.returncode==0)==success, log[-3000:]
        if success:
            assert p.stdout.rstrip().endswith("PASS") and "step=2 " in log, log[-3000:]
        return log
    log=run("headroom",32,"apex_v42=1\ncheckpoint_snapshot=host\ncheckpoint_chunk_mib=1\n",True)
    assert "batch=32 context=128" in log and "checkpoint_v3_staging_host_cached=" in log
    assert "training_tokens=8192" in log
    log=run("profile",1,"apex_v42=1\nphoenix_graph=0\nprofile_kernels=1\n",True)
    assert "graph_replay=0" in log and "kernel_profiling_active=" in log
    run("invalid_profile",1,"apex_v42=1\nprofile_kernels=1\n",False)
    run("invalid_batch",33,"apex_v42=1\n",False)
