#!/usr/bin/env python3
"""A toy mixture-of-experts layer timed on ringlink or Gloo.

Each rank holds one expert (a small feed-forward network) and a batch of
tokens. A gate picks an expert per token; tokens travel to their expert and
back with two all_to_all_single calls (dispatch and combine), each block
padded to a fixed capacity so every rank sends equal blocks, as in GShard /
Switch Transformer. Per-peer messages are small: TOKENS/world tokens of DIM
floats.

Env: BACKEND (ringlink|gloo), TOKENS per rank (256), DIM (64), STEPS (50)
Prints the median time per layer, the slowest rank's, and the time spent in
the two all-to-alls.
"""
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn

import ringlink  # noqa: F401

backend = os.environ.get("BACKEND", "ringlink")
tokens, dim, steps = (int(os.environ.get(k, d)) for k, d in (("TOKENS", "256"), ("DIM", "64"), ("STEPS", "50")))
os.environ.setdefault("GLOO_SOCKET_IFNAME", "eth0" if os.path.exists("/sys/class/net/eth0") else "lo")
dist.init_process_group(backend)
rank, p = dist.get_rank(), dist.get_world_size()
torch.set_num_threads(1)
torch.manual_seed(rank)

gate = nn.Linear(dim, p)
expert = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
capacity = tokens // p  # tokens each rank may send to each expert

layer_times, comm_times = [], []
with torch.no_grad():
    for step in range(steps + 5):
        x = torch.randn(tokens, dim)
        dist.barrier()
        start = time.perf_counter()
        choice = gate(x).argmax(1)
        send = torch.zeros(p, capacity, dim)
        for e in range(p):
            picked = x[choice == e][:capacity]  # tokens over capacity are dropped, as in Switch
            send[e, : len(picked)] = picked
        recv = torch.empty_like(send)
        c0 = time.perf_counter()
        dist.all_to_all_single(recv, send)          # dispatch
        c1 = time.perf_counter()
        out = expert(recv.view(-1, dim)).view(p, capacity, dim)
        back = torch.empty_like(out)
        c2 = time.perf_counter()
        dist.all_to_all_single(back, out)           # combine
        c3 = time.perf_counter()
        if step >= 5:
            layer_times.append(c3 - start)
            comm_times.append((c1 - c0) + (c3 - c2))

t = torch.tensor([sorted(layer_times)[len(layer_times) // 2], sorted(comm_times)[len(comm_times) // 2]],
                 dtype=torch.float64)
dist.all_reduce(t, op=dist.ReduceOp.MAX)
if rank == 0:
    print(f"moe backend={backend} world={p} tokens={tokens} dim={dim} per_peer_bytes={capacity * dim * 4} "
          f"layer_ms={t[0] * 1e3:.2f} alltoall_ms={t[1] * 1e3:.2f}")
dist.barrier()
dist.destroy_process_group()
