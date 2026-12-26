"""Matched native training evidence for v0.9.5, v0.9.6 and v0.9.7 (Apex V3); requires local Vulkan hardware/builds."""
import argparse
import hashlib
import json
import math
import pathlib
import re
import struct
import subprocess
import time
from dataclasses import asdict
from biocompute_cli import Settings, train_command

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def field(log,key,optional=False):
    m=re.search(r"\b"+re.escape(key)+r"=([^\s]+)",log)
    if not m:
        if optional:return None
        raise ValueError("Missing "+key)
    x=float(m.group(1))
    if not math.isfinite(x):raise ValueError("Nonfinite "+key)
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("settings","train","val","out","build"):
        p.add_argument("--"+name,required=True,type=pathlib.Path)
    p.add_argument("--control-build",type=pathlib.Path,help="Optional actual v0.9.4.1 build; otherwise same-build legacy path")
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--validation-delta",type=float,default=.05)
    p.add_argument("--initial",default="")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--v22-experiment",choices=("backward","checkpoint","both","deep","graph","full","tuned"),help="Compare V2.2 switches against V2.1 fast path, using the same build and precision")
    p.add_argument("--v3-experiment",choices=("gemm","full","tuned"),help="Apex V3 candidate against the V2.2 full FP32 control (deep, graph replay, async checkpoint). gemm = V3 kernels only; full = plus whole-step graph; tuned = full plus correctness-gated autotuning (cold tuning included in timing)")
    p.add_argument("--v22-control",choices=("v21","initial"),default="v21",help="Initial = previously tested V2.2 backward fusion and async checkpoint; no deep/graph")
    p.add_argument("--min-runtime-tps",type=float,default=None,help="Optional candidate end-to-end target; requires operator-attested stock FP32 test")
    p.add_argument("--stock-attested",action="store_true",help="Operator attests factory clocks and power limit; not independently verified")
    p.add_argument("--matrix-experiment",action="store_true",help="Compare packed FP32 accumulation with experimental cooperative matrices; not a matched arithmetic benchmark")
    a=p.parse_args()
    if not 1<=a.repeats<=10 or not 1<=a.steps<=100000 or not math.isfinite(a.validation_delta) or a.validation_delta<0:
        p.error("Invalid repeat, step or validation tolerance")
    cfg=Settings(**json.loads(a.settings.read_text(encoding="utf-8")))
    cfg.steps=a.steps
    cfg.profile_gpu=False;cfg.profile_kernels=False
    if cfg.dynamic_scale:p.error('Adaptive precision requires a separate experiment; not a matched FP32 performance comparison')
    if a.v22_experiment:
        if a.control_build or a.matrix_experiment or cfg.rdna4 or cfg.matrix:p.error('V2.2 experiment requires same build and non-RDNA4 profile')
        cfg.fast_path=True;cfg.v22=a.v22_experiment!='checkpoint';cfg.async_checkpoint=a.v22_experiment in ('checkpoint','both','full','tuned');cfg.deep_v22=a.v22_experiment in ('deep','graph','full','tuned');cfg.graph_replay=a.v22_experiment in ('graph','full')
        if cfg.graph_replay:cfg.autotune=False
        if a.v22_experiment=='tuned':cfg.autotune=True
    if a.v3_experiment:
        if a.v22_experiment or a.control_build or a.matrix_experiment or cfg.rdna4 or cfg.matrix or cfg.mixed:p.error("V3 experiment uses the same build, FP32 and the non-RDNA4 profile, and excludes V2.2 experiments")
        if cfg.accumulation!=1 and a.v3_experiment!="gemm":p.error("Whole-step V3 experiments require accumulation 1")
        cfg.fast_path=True;cfg.v22=True;cfg.deep_v22=True;cfg.async_checkpoint=True;cfg.graph_replay=True;cfg.recompute=False;cfg.autotune=False
    if a.v22_control!="v21" and not a.v22_experiment:p.error("V2.2 control requires V2.2 experiment")
    if a.min_runtime_tps is not None and (not a.stock_attested or not (a.v22_experiment or a.v3_experiment) or cfg.mixed or not math.isfinite(a.min_runtime_tps) or a.min_runtime_tps<=0):p.error("Performance gate requires a positive target and stock-attested V2.2 FP32 experiment")
    cfg.validate()
    if cfg.matrix!=a.matrix_experiment or (a.matrix_experiment and a.control_build):p.error("Matrix experiment requires matrix settings, explicit flag and same-build control")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    evidence={"settings":asdict(cfg),"train_sha256":sha(a.train),"val_sha256":sha(a.val),
              "initial_sha256":sha(a.initial) if a.initial else None,"stock_attested":a.stock_attested,"v22_experiment":a.v22_experiment,"v3_experiment":a.v3_experiment,"v22_control":a.v22_control,"min_runtime_tps":a.min_runtime_tps,"runs":[]}
    report=out/"comparison.json"
    def save():report.write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    def run(label,build,fast,old=False):
        s=Settings(**asdict(cfg));s.build=str(build.resolve());s.fast_path=fast or bool(a.v22_experiment)
        s.v22=cfg.v22 and fast
        s.async_checkpoint=cfg.async_checkpoint and fast
        s.deep_v22=cfg.deep_v22 and fast
        s.graph_replay=cfg.graph_replay and fast
        if not fast and a.v22_control=='initial':s.v22=True;s.async_checkpoint=True
        if not fast and a.v22_experiment=='tuned':s.autotune=False
        if a.v3_experiment:
            s.fast_path=True;s.v22=True;s.deep_v22=True;s.async_checkpoint=True;s.graph_replay=True
            s.apex_v3=fast;s.whole_step=fast and a.v3_experiment in ("full","tuned");s.autotune=fast and a.v3_experiment=="tuned"
        s.fused_qkv=cfg.fused_qkv and s.fast_path
        s.rdna4=cfg.rdna4 and fast
        s.matrix=cfg.matrix and fast
        if cfg.matrix and not a.matrix_experiment:raise ValueError("Matrix arithmetic requires explicit experiment flag")
        # Native half is compared only against the same candidate runtime with identical arithmetic.
        if old and s.native_half:raise ValueError("v0.9.4.1 has no native-half training path")
        # Cache warmth and profiling must not differ across the A/B test.
        s.cache_file=""
        # Tuned V3 runs tune cold in their own fresh cache, so tuning cost is inside the timing.
        if a.v3_experiment=="tuned" and fast:s.cache_file=str(out/(label+"-tuning-cache.bin"))
        checkpoint=out/(label+".bin");options=out/(label+".opts")
        cmd=train_command(s,a.train,a.val,checkpoint,options,initial=a.initial)
        if old:
            options.write_text("".join(line for line in options.read_text().splitlines(keepends=True)
                                       if not line.startswith(("fast_path=","profile_gpu=","fused_qkv=","native_half=","rdna4=","matrix=","matrix_wave=","v22=","async_checkpoint=","deep_v22=","graph_replay=","profile_kernels=","dynamic_scale=","apex_v3=","whole_step=","apex_v31=","f16_accumulate=","matrix_auto=","kernel_profile="))),encoding="utf-8")
        start=time.perf_counter()
        with (out/(label+".log")).open("w",encoding="utf-8") as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        wall=time.perf_counter()-start
        log=(out/(label+".log")).read_text(encoding="utf-8",errors="replace")
        record={"label":label,"build":str(build.resolve()),"fast_path":s.fast_path,"candidate":fast,"v22":s.v22,"async_checkpoint":s.async_checkpoint,"deep_v22":s.deep_v22,"graph_replay":s.graph_replay,"autotune":s.autotune,"apex_v3":s.apex_v3,"whole_step":s.whole_step,"process_wall_s":wall,"return_code":result.returncode}
        evidence["runs"].append(record);save()
        if result.returncode or not re.search(r"^PASS\s*$",log,re.M):raise RuntimeError(label+" failed; see log")
        with checkpoint.open("rb") as f:header=f.read(56)
        if len(header)!=56 or struct.unpack_from("<I",header,40)[0]!=a.steps:raise RuntimeError("Wrong checkpoint step")
        tokens=s.batch*s.context*s.accumulation*a.steps
        record.update(tokens=tokens,process_tokens_per_s=tokens/wall,validation_loss=field(log,"validation_loss"),
                      checkpoint_bytes=checkpoint.stat().st_size,checkpoint_sha256=sha(checkpoint),
                      training_wall_s=field(log,"training_wall_seconds",True),
                      runtime_reported_wall_s=field(log,"training_wall_seconds_including_validation",True),
                      precision_fallback="precision_fallback=fp32" in log,native_half_active=field(log,"native_half_active",True),matrix_active=field(log,"matrix_active",True),matrix_calls=field(log,"matrix_calls",True),matrix_shape_fallbacks=field(log,"matrix_shape_fallbacks",True))
        for key in ("profile_batch_s","profile_forward_s","profile_backward_s","profile_optimizer_s","profile_checkpoint_s","profile_sync_submissions","end_to_end_tokens_per_second","qkv_backward_calls","async_snapshots","checkpoint_snapshot_s","checkpoint_disk_s","checkpoint_wait_s","graph_records","graph_replays","activation_aliases","direct_snapshots","small_uploads","loss_scale","loss_scale_retries","apex_v3_calls","fused_steps","profile_fused_step_s"):
            record[key]=field(log,key,True)
        save();return record
    pairs=[]
    for i in range(a.repeats):
        control=("control-"+str(i),a.control_build or a.build,False,bool(a.control_build))
        candidate=("candidate-"+str(i),a.build,True,False)
        if i%2:c=run(*candidate);b=run(*control)
        else:b=run(*control);c=run(*candidate)
        pairs.append({"speedup":c["process_tokens_per_s"]/b["process_tokens_per_s"],
                      "runtime_speedup":(c["end_to_end_tokens_per_second"]/b["end_to_end_tokens_per_second"] if c["end_to_end_tokens_per_second"] and b["end_to_end_tokens_per_second"] else None),
                      "validation_delta":c["validation_loss"]-b["validation_loss"],
                      "precision_matched":not(b["precision_fallback"] or c["precision_fallback"]) and (not cfg.native_half or b["native_half_active"]==c["native_half_active"]==1)})
    evidence["pairs"]=pairs
    evidence["arithmetic_matched"]=not a.matrix_experiment
    evidence["validation_gate"]=all(abs(x["validation_delta"])<=a.validation_delta and x["precision_matched"] for x in pairs)
    if a.v22_experiment:
        evidence["validation_gate"] &= all((not r["v22"] or (r["qkv_backward_calls"] or 0)>0) and (not r["async_checkpoint"] or (r["async_snapshots"] or 0)>0) for r in evidence["runs"] if r["candidate"])
    if a.v22_experiment:
        evidence["validation_gate"] &= all((not r["deep_v22"] or (r["small_uploads"] or 0)>0) and (not r["graph_replay"] or ((r["graph_records"] or 0)>0 and (a.steps<3 or (r["graph_replays"] or 0)>0))) for r in evidence["runs"] if r["candidate"])
    if a.v3_experiment:
        # The candidate must actually have run V3 GEMMs (and the fused step when requested); a silent fallback fails the gate.
        evidence["validation_gate"] &= all((r["apex_v3_calls"] or 0)>0 and (not r["whole_step"] or (r["fused_steps"] or 0)>0) and (r["graph_records"] or 0)>0 for r in evidence["runs"] if r["candidate"])
    evidence["performance_gate"]=None if a.min_runtime_tps is None else all((r["end_to_end_tokens_per_second"] or 0)>=a.min_runtime_tps for r in evidence["runs"] if r["candidate"])
    if a.matrix_experiment:
        evidence["validation_gate"] &= all(r["matrix_active"]==1 and (r["matrix_calls"] or 0)>0 for r in evidence["runs"] if r["fast_path"])
    evidence["note"]="Process wall time includes setup, checkpointing and final validation. Old runtime's internal timer excludes final validation/checkpoint. Results are not independently verified hardware evidence."
    save();print(json.dumps(pairs,indent=2))
    print("Evidence:",report)
    return 0 if evidence["validation_gate"] and evidence["performance_gate"] is not False else 2

if __name__=="__main__":raise SystemExit(main())
