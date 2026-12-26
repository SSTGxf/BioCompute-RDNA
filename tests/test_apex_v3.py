"""Apex Tech V3 end-to-end checks against the V2.2 deep path (software or hardware Vulkan).

Every V3 mode must reproduce the V2.2 deep checkpoint within the same tolerance used by
the v0.9.5/v0.9.6 tests, resume correctly, reject invalid option combinations, and stop
on nonfinite training instead of writing a corrupted model.
"""
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

def field(log,name):
    match=re.search(r"\b"+name+r"=([^\s]+)",log)
    assert match,name
    return float(match.group(1))

def compare(a,b):
    x,y=a.read_bytes(),b.read_bytes()
    assert x[:56]==y[:56] and len(x)==len(y),(a,b)
    for (u,),(v,) in zip(struct.iter_unpack("<f",x[56:]),struct.iter_unpack("<f",y[56:])):
        assert math.isfinite(u) and math.isfinite(v) and abs(u-v)<=2e-5+2e-4*abs(v),(u,v)

BASE="fast_path=1\ninterval=1\nclip=0.01\nv22=1\ndeep_v22=1\n"

def main():
    exe,shaders=map(lambda p:pathlib.Path(p).resolve(),sys.argv[1:3])
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp)
        train,val=root/"train.u32",root/"val.u32"
        train.write_bytes(struct.pack("<128I",*(i%64 for i in range(128))))
        val.write_bytes(struct.pack("<64I",*((i*7)%64 for i in range(64))))
        odd_train,odd_val=root/"odd_train.u32",root/"odd_val.u32"
        odd_train.write_bytes(struct.pack("<96I",*((i*5)%13 for i in range(96))))
        odd_val.write_bytes(struct.pack("<48I",*((i*3)%13 for i in range(48))))
        def run(name,extra="",steps=3,resume=None,drop=".1",expect_fail=False,shape=("2","4","32","4","5","64"),corpus=(train,val)):
            out=root/(name+".bin");opt=root/(name+".txt")
            opt.write_text(BASE+extra)
            cmd=[str(exe),*shape,str(steps),str(shaders),"0",drop,".001","--corpus",str(corpus[0]),str(corpus[1]),str(out)]
            if resume:cmd.append(str(resume))
            p=subprocess.run(cmd+["--options",str(opt)],capture_output=True,text=True,timeout=300)
            if expect_fail:
                assert p.returncode!=0 and "PASS" not in p.stdout,(name,p.stdout[-2000:])
                return out,p.stdout+p.stderr
            print(name,p.stdout[-1500:],p.stderr,flush=True)
            assert p.returncode==0 and "PASS" in p.stdout,name
            return out,p.stdout
        deep,deep_log=run("deep")
        assert field(deep_log,"apex_v3_calls")==0 and field(deep_log,"fused_steps")==0

        v3,v3_log=run("v3","apex_v3=1\n")
        compare(deep,v3)
        assert field(v3_log,"apex_v3_active")==1 and field(v3_log,"apex_v3_calls")>0
        assert abs(field(v3_log,"validation_loss")-field(deep_log,"validation_loss"))<1e-4

        graph,graph_log=run("v3_graph","apex_v3=1\ngraph_replay=1\n")
        compare(deep,graph)
        assert field(graph_log,"graph_records")>0 and field(graph_log,"graph_replays")>0

        fused,fused_log=run("v3_fused","apex_v3=1\nwhole_step=1\n")
        compare(deep,fused)
        assert field(fused_log,"fused_steps")==3

        full,full_log=run("v3_full","apex_v3=1\nwhole_step=1\ngraph_replay=1\nasync_checkpoint=1\n")
        compare(deep,full)
        assert field(full_log,"fused_steps")==3 and field(full_log,"graph_replays")>0
        # One submission per step instead of separate forward/backward/loss/optimizer round trips.
        assert field(full_log,"profile_sync_submissions")<field(deep_log,"profile_sync_submissions")
        compare(root/"deep.bin.step1",root/"v3_full.bin.step1")

        # Resume from a whole-step periodic checkpoint reproduces the uninterrupted run.
        resumed,_=run("v3_resumed","apex_v3=1\nwhole_step=1\ngraph_replay=1\nasync_checkpoint=1\n",resume=root/"v3_full.bin.step1")
        compare(full,resumed)

        # Autotuning together with graph replay: tune on the first step, then record graphs.
        cache=root/"pipeline.bin"
        tune="apex_v3=1\nwhole_step=1\ngraph_replay=1\nautotune=1\ncache_file="+str(cache)+"\n"
        tuned,tuned_log=run("v3_tuned",tune)
        compare(deep,tuned)
        assert "runtime_tune=" in tuned_log
        assert field(tuned_log,"graph_records")>0 and field(tuned_log,"fused_steps")==2
        assert pathlib.Path(str(cache)+".winners").read_text().startswith("apex-v3-1:")
        reused,reused_log=run("v3_reused",tune)
        compare(tuned,reused)
        assert "runtime_tune_cache_hit=" in reused_log and "runtime_tune_cache_rejected" not in reused_log

        # Zero dropout path and a second shape whose GEMMs use the V2 fallback for unaligned widths.
        d0,_=run("deep0",drop="0");v0,_=run("v30","apex_v3=1\nwhole_step=1\ngraph_replay=1\n",drop="0")
        compare(d0,v0)
        odd=dict(shape=("2","3","6","3","2","13"),corpus=(odd_train,odd_val))
        odd_deep,_=run("odd_deep",**odd)
        odd_v3,odd_log=run("odd_v3","apex_v3=1\nwhole_step=1\n",**odd)
        assert field(odd_log,"fused_steps")==3
        compare(odd_deep,odd_v3)

        # Invalid combinations are rejected before any GPU work.
        for name,extra in (("bad_mixed","apex_v3=1\nmixed=1\n"),("bad_step","whole_step=1\n"),
                           ("bad_accum","apex_v3=1\nwhole_step=1\naccumulation=2\n"),
                           ("bad_scale","apex_v3=1\nwhole_step=1\nmixed=1\ndynamic_scale=1\n"),
                           ("bad_graph_tune","graph_replay=1\nautotune=1\n")):
            _,log=run(name,extra,expect_fail=True)
            assert "Invalid options" in log,(name,log[-500:])

        # Nonfinite training must stop with an error and leave no final checkpoint.
        weights=root/"huge.bin"
        count=64*32+4*32+5*(2*32+4*32*32+32+2*32+32*128+128+128*32+32)+2*32
        weights.write_bytes(struct.pack("<f",3e37)*count)
        bad,bad_log=run("nonfinite","apex_v3=1\nwhole_step=1\ninitial_weights="+str(weights)+"\n",expect_fail=True)
        assert "Nonfinite" in bad_log and not bad.exists(),bad_log[-500:]
    print("Apex V3 end-to-end PASS")

if __name__=="__main__":main()
