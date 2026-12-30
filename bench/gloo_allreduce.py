#!/usr/bin/env python3
"""Gloo baseline: the same all-reduce sweep as ringlink_collective, run
through torch.distributed's Gloo backend in the same containers, with the
same shaping, sizes and timing method:

  - barrier before every iteration, so each starts together;
  - each iteration's time is the slowest rank's (all-reduce MAX of times);
  - median with p5/p95; busbw = algbw * 2(p-1)/p.

Gloo is left at its defaults; nothing is tuned down.

Usage: RANK=.. WORLD_SIZE=.. MASTER_ADDR=.. MASTER_PORT=.. gloo_allreduce.py [max_bytes] [csv] [op]
op: allreduce (default) | allgather | reduce_scatter | alltoall. As in
ringlink_collective, bytes is the full buffer each rank ends with (or
starts with, for reduce_scatter); busbw uses (p-1)/p for the last three.
"""
import os
import sys
import time

import torch
import torch.distributed as dist

max_bytes = int(sys.argv[1]) if len(sys.argv) > 1 else 64 << 20
csv_path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
op = sys.argv[3] if len(sys.argv) > 3 else "allreduce"

os.environ.setdefault("GLOO_SOCKET_IFNAME", "eth0")
dist.init_process_group("gloo")
rank, p = dist.get_rank(), dist.get_world_size()
factor = 2 * (p - 1) / p if op == "allreduce" else (p - 1) / p

rows = []
if rank == 0:
    print(f"# gloo {op}, {p} ranks, torch {torch.__version__}")
    print(f"{'bytes':>12} {'median_us':>10} {'p5_us':>10} {'p95_us':>10} {'algbw_GBs':>10} {'busbw_GBs':>10}")
size = 1024
while size <= max_bytes:
    t = torch.zeros(size // 4, dtype=torch.float32)
    slice_ = t.numel() // p
    big, small = torch.zeros(slice_ * p), torch.zeros(slice_)
    run = {
        "allreduce": lambda: dist.all_reduce(t),
        "allgather": lambda: dist.all_gather_into_tensor(big, small),
        "reduce_scatter": lambda: dist.reduce_scatter_tensor(small, big),
        "alltoall": lambda: dist.all_to_all_single(big.clone(), big),
    }[op]
    iters = max(5, min(200, (512 << 20) // size))
    times = []
    for i in range(-2, iters):
        dist.barrier()
        start = time.perf_counter()
        run()
        elapsed = (time.perf_counter() - start) * 1e6
        if i >= 0:
            times.append(elapsed)
    tt = torch.tensor(times, dtype=torch.float64)
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)
    s = sorted(tt.tolist())
    pct = lambda q: s[int(q * (len(s) - 1))]
    med = pct(0.5)
    algbw = size / med / 1e3
    if rank == 0:
        print(f"{size:>12} {med:>10.1f} {pct(0.05):>10.1f} {pct(0.95):>10.1f} {algbw:>10.4f} {algbw * factor:>10.4f}")
        rows.append(f"{op},{p},{size},{med:.1f},{pct(0.05):.1f},{pct(0.95):.1f},{algbw:.5f},{algbw * factor:.5f},gloo,0")
    size *= 4

if rank == 0 and csv_path:
    with open(csv_path, "w") as f:
        f.write("op,ranks,bytes,median_us,p5_us,p95_us,algbw_GBs,busbw_GBs,algo,predicted_us\n")
        f.write("\n".join(rows) + "\n")
dist.destroy_process_group()
