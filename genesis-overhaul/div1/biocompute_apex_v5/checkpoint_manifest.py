"""Checkpoint manifest validator (no file loading / no training)."""
from __future__ import annotations
import hashlib, re
from pathlib import Path
SHA=re.compile(r"^[0-9a-f]{64}$")

def validate_manifest(m:dict, base_dir=None, verify_hashes=False):
    errors=[]; warnings=[]
    for k in ("format_version","step","workload_signature","shards"):
        if k not in m: errors.append(f"missing:{k}")
    if errors: return {"ok":False,"errors":errors,"warnings":warnings}
    if m["format_version"]!=1: errors.append("unsupported_format_version")
    if not isinstance(m["step"],int) or m["step"]<0: errors.append("bad_step")
    if not isinstance(m["shards"],list) or not m["shards"]: errors.append("no_shards")
    seen=set(); total=0
    for s in m.get("shards",[]):
        name=s.get("name","")
        if not name or name in seen: errors.append(f"duplicate_or_empty_shard:{name}")
        seen.add(name)
        if ".." in Path(name).parts or Path(name).is_absolute(): errors.append(f"unsafe_shard_path:{name}")
        if not SHA.match(str(s.get("sha256",""))): errors.append(f"bad_sha256:{name}")
        if not isinstance(s.get("size_bytes"),int) or s["size_bytes"]<=0: errors.append(f"bad_size:{name}")
        else: total+=s["size_bytes"]
        if base_dir and verify_hashes and not errors:
            p=Path(base_dir)/name
            if not p.is_file(): errors.append(f"missing_file:{name}")
            else:
                h=hashlib.sha256(p.read_bytes()).hexdigest()
                if h!=s["sha256"]: errors.append(f"hash_mismatch:{name}")
                if p.stat().st_size!=s["size_bytes"]: errors.append(f"size_mismatch:{name}")
    if "total_bytes" in m and m["total_bytes"]!=total: errors.append("total_bytes_mismatch")
    return {"ok":not errors,"errors":errors,"warnings":warnings,"total_bytes":total,"shard_count":len(seen)}

def build_manifest(step,workload_signature,shard_bytes:dict):
    shards=[{"name":n,"sha256":hashlib.sha256(b).hexdigest(),"size_bytes":len(b)}
            for n,b in sorted(shard_bytes.items())]
    return {"format_version":1,"step":step,"workload_signature":workload_signature,
            "shards":shards,"total_bytes":sum(s["size_bytes"] for s in shards)}
