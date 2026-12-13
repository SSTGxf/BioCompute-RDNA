"""Compare opt-in v0.9.5 against the legacy runtime and verify checkpoint resume."""
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

def field(log, name):
    match = re.search(r"\b"+name+r"=([^\s]+)", log)
    assert match, name
    return float(match.group(1))

def compare(a,b):
    x,y=a.read_bytes(),b.read_bytes()
    assert x[:56]==y[:56] and len(x)==len(y)
    for (u,),(v,) in zip(struct.iter_unpack("<f",x[56:]),struct.iter_unpack("<f",y[56:])):
        assert math.isfinite(u) and math.isfinite(v) and abs(u-v)<=2e-5+2e-4*abs(v),(u,v)

def main():
    exe,shaders=map(lambda p:pathlib.Path(p).resolve(),sys.argv[1:3])
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp)
        train,val=root/"train.u32",root/"val.u32"
        train.write_bytes(struct.pack("<128I",*(i%64 for i in range(128))))
        val.write_bytes(struct.pack("<64I",*((i*7)%64 for i in range(64))))
        def run(name,fast,steps=3,resume=None,drop=".1",extra=""):
            out=root/(name+".bin");opt=root/(name+".txt")
            opt.write_text(f"fast_path={int(fast)}\ninterval=1\nclip=0.01\n"+extra)
            cmd=[str(exe),"2","4","32","4","5","64",str(steps),str(shaders),"0",drop,".001",
                 "--corpus",str(train),str(val),str(out)]
            if resume:cmd.append(str(resume))
            p=subprocess.run(cmd+["--options",str(opt)],capture_output=True,text=True,timeout=120)
            print(p.stdout,p.stderr,flush=True)
            assert p.returncode==0 and "PASS" in p.stdout
            assert field(p.stdout,"training_tokens") == (steps-(1 if resume else 0))*8
            assert field(p.stdout,"training_wall_seconds_including_validation")>=field(p.stdout,"training_wall_seconds")
            return out,p.stdout
        legacy,base=run("legacy",False)
        fast,log=run("fast",True)
        compare(legacy,fast)
        assert abs(field(base,"validation_loss")-field(log,"validation_loss"))<1e-4
        assert field(log,"profile_sync_submissions")<field(base,"profile_sync_submissions")
        assert field(log,"descriptor_hits")>0
        assert field(log,"descriptor_allocations")<field(base,"descriptor_allocations")
        first,_=run("first",False,steps=1)
        resumed,_=run("resumed",True,resume=first)
        compare(fast,resumed)
        legacy0,_=run("legacy0",False,drop="0")
        fast0,_=run("fast0",True,drop="0")
        compare(legacy0,fast0)
        # The opt-in path must also work when recomputation disables grouped submission.
        rec,rec_log=run("rec",True,extra="recompute=1\n")
        compare(fast,rec)
        assert field(rec_log,"grouped_layers")==0
        mixed0,_=run("mixed0",False,extra="mixed=1\n")
        mixed1,_=run("mixed1",True,extra="mixed=1\n")
        compare(mixed0,mixed1)
        cache=root/"pipeline.bin"
        tune_opts=f"autotune=1\ncache_file={cache}\n"
        tuned,tune_log=run("tuned",True,extra=tune_opts)
        compare(fast,tuned)
        assert "runtime_tune=" in tune_log
        assert pathlib.Path(str(cache)+".winners").is_file()
        reused,reuse_log=run("reused",True,extra=tune_opts)
        compare(tuned,reused)
        assert "runtime_tune_cache_hit=" in reuse_log
        prof,prof_log=run("prof",True,extra="profile_gpu=1\n")
        compare(fast,prof)
        assert field(prof_log,"profile_gpu_samples")>=0 and field(prof_log,"profile_gpu_ms")>=0
        qkv,_=run("qkv",True,extra="fused_qkv=1\n")
        compare(fast,qkv)
        native,native_log=run("native",True,extra="mixed=1\nnative_half=1\n")
        assert field(native_log,"native_half_active") in (0,1)
        if field(native_log,"native_half_active")==0:compare(mixed1,native)
        else:assert abs(field(native_log,"validation_loss")-field(log,"validation_loss"))<.05
        v22,v22log=run("v22",True,extra="v22=1\n")
        compare(fast,v22)
        assert field(v22log,"qkv_backward_calls")==15
        async_out,async_log=run("async",True,extra="v22=1\nasync_checkpoint=1\n")
        compare(v22,async_out)
        assert field(async_log,"async_snapshots")==3
        compare(root/"async.bin.step1",root/"v22.bin.step1")
        resumed22,_=run("resumed22",True,resume=root/"async.bin.step1",extra="v22=1\nasync_checkpoint=1\n")
        compare(v22,resumed22)
        tuned22,_=run("tuned22",True,extra="v22=1\nautotune=1\n")
        compare(v22,tuned22)
        deep,deep_log=run("deep",True,extra="v22=1\ndeep_v22=1\n")
        compare(v22,deep)
        assert field(deep_log,"activation_aliases")==4
        graph,graph_log=run("graph",True,extra="v22=1\ndeep_v22=1\ngraph_replay=1\nasync_checkpoint=1\n")
        compare(deep,graph)
        assert field(graph_log,"graph_records")==4 and field(graph_log,"graph_replays")>=2
        assert field(graph_log,"profile_sync_submissions")<field(deep_log,"profile_sync_submissions")
        resumed_graph,_=run("resumed_graph",True,resume=root/"graph.bin.step1",extra="v22=1\ndeep_v22=1\ngraph_replay=1\n")
        compare(graph,resumed_graph)
        deep_tuned,_=run("deep_tuned",True,extra="v22=1\ndeep_v22=1\nautotune=1\n")
        compare(deep,deep_tuned)
        kp,kplog=run("kernel_profile",True,extra="v22=1\ndeep_v22=1\nprofile_kernels=1\n")
        compare(deep,kp)
        if field(kplog,"kernel_profiling_active"):assert "kernel_profile_id=" in kplog
        assert field(graph_log,"small_uploads")>0
        assert 0<=field(graph_log,"direct_snapshots")<=field(graph_log,"async_snapshots")
        scale_opts="v22=1\nmixed=1\ndynamic_scale=1\nasync_checkpoint=1\n"
        scaled,scaled_log=run("scaled",True,extra=scale_opts)
        assert struct.unpack_from("<I",scaled.read_bytes(),4)[0]==2
        assert struct.unpack_from("<I",scaled.read_bytes(),len(scaled.read_bytes())-16)[0]==0x53434c32
        assert abs(field(scaled_log,"validation_loss")-field(log,"validation_loss"))<.05
        scale_resumed,scale_log=run("scale_resumed",True,resume=root/"scaled.bin.step1",extra=scale_opts)
        compare(scaled,scale_resumed)
        assert scaled.read_bytes()[-16:]==scale_resumed.read_bytes()[-16:]
        assert "loss_scale_restored=" in scale_log
        # Exercise the growth boundary using a valid synthetic precision trailer.
        growth_input=root/"growth-input.bin";raw=bytearray((root/"scaled.bin.step1").read_bytes())
        struct.pack_into("<I",raw,len(raw)-8,127);growth_input.write_bytes(raw)
        if struct.unpack_from("<I",raw,len(raw)-4)[0]==1:
            growth,growth_log=run("growth",True,steps=2,resume=growth_input,extra=scale_opts)
            assert "loss_scale_grow=" in growth_log or "loss_scale_retry=" in growth_log or "precision_fallback=fp32" in growth_log
    print("Apex v0.9.5 and v0.9.6 fast path PASS")

if __name__=="__main__":main()
