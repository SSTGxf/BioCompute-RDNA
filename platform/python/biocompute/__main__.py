"""Developer diagnostics: ``python -m biocompute [info|devices|ops|selftest|bench]``."""
from __future__ import annotations

import argparse
import json
import sys
import time

import biocompute as bc


def cmd_info(_):
    info = bc.system_info()
    print(f"BioCompute {bc.__version__} (ABI {bc.ABI_VERSION})")
    print(f"Vulkan: {info.get('vulkan_status')}")
    for d in info["devices"]:
        c = d["capabilities"]
        mem = c.get("memory_bytes", 0) / 2**30
        tag = " [software]" if c.get("software") else ""
        print(f"  {d['device']:7s} {c['name']}{tag}  api={c['api']}  profile={c['profile']}  memory={mem:.1f} GiB")


def cmd_devices(_):
    print(json.dumps(bc.devices(), indent=2))


def cmd_ops(_):
    for op in bc.ops():
        print(f"{op['name']:24s} kernels={','.join(op['kernels']):18s} differentiable={op['differentiable']}")


def cmd_selftest(args):
    """Quick correctness check of the selected device against the CPU reference."""
    dev = bc.device(args.device)
    bc.manual_seed(0)
    a, b = bc.randn((65, 33)), bc.randn((33, 17))
    ref = (a @ b).tolist()
    got = (a.to(dev) @ b.to(dev)).tolist()
    err = max(abs(x - y) for r1, r2 in zip(ref, got) for x, y in zip(r1, r2))
    model = bc.nn.Sequential(bc.nn.Linear(16, 32), bc.nn.GELU(), bc.nn.Linear(32, 4)).to(dev)
    opt = bc.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = bc.randn((64, 16), device=dev), bc.randn((64, 4), device=dev)
    first = last = None
    for _ in range(30):
        opt.zero_grad()
        loss = bc.nn.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        last = loss.item()
        first = first if first is not None else last
    ok = err < 1e-3 and last < first
    print(json.dumps({"device": str(dev), "matmul_max_abs_error_vs_cpu": err, "train_loss_first": first,
                      "train_loss_last": last, "passed": ok, "stats": dev.stats()}, indent=2))
    return 0 if ok else 1


def cmd_bench(args):
    """Measured matmul throughput on the selected device (no claims beyond this run)."""
    dev = bc.device(args.device)
    n = args.size
    a, b = bc.randn((n, n), device=dev), bc.randn((n, n), device=dev)
    (a @ b).sum().item()
    dev.synchronize()
    t = time.perf_counter()
    for _ in range(args.repeats):
        c = a @ b
    c.sum().item()
    dev.synchronize()
    dt = (time.perf_counter() - t) / args.repeats
    print(json.dumps({"device": str(dev), "name": dev.capabilities.get("name"), "size": n,
                      "seconds_per_matmul": dt, "gflops": 2 * n ** 3 / dt / 1e9,
                      "note": "BioCompute platform reference GEMM; Apex Tech kernels are separate"}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m biocompute")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("info")
    sub.add_parser("devices")
    sub.add_parser("ops")
    s = sub.add_parser("selftest")
    s.add_argument("--device", default="cpu")
    b = sub.add_parser("bench")
    b.add_argument("--device", default="cpu")
    b.add_argument("--size", type=int, default=512)
    b.add_argument("--repeats", type=int, default=5)
    args = p.parse_args(argv)
    fn = {"info": cmd_info, "devices": cmd_devices, "ops": cmd_ops, "selftest": cmd_selftest,
          "bench": cmd_bench}.get(args.cmd or "info")
    return fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
