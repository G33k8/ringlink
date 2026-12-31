#!/usr/bin/env python3
"""ringlink through torch.distributed, on 3 local processes (not a power of
two, so recursive doubling's fold path runs too).

Run: python tests/test_torch_backend.py   (exits non-zero on failure)
"""
import os
import random
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import ringlink  # noqa: F401  registers the backend

WORLD = 3


def free_port():
    # Below the kernel's ephemeral range, so no listener or outgoing
    # connection can take it between this check and the test's bind.
    while True:
        port = random.randint(20000, 32000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass


def collectives(rank, world, port):
    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)

    for dtype in (torch.float32, torch.float64, torch.int32, torch.int64):
        t = torch.arange(10, dtype=dtype) + rank
        dist.all_reduce(t)
        assert torch.equal(t, torch.arange(10, dtype=dtype) * world + sum(range(world))), (dtype, t)
    t = torch.tensor([float(rank)])
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    assert t.item() == world - 1

    # Non-contiguous tensors are reduced through a contiguous copy.
    m = torch.ones(4, 6)[:, ::2] * (rank + 1)
    dist.all_reduce(m)
    assert torch.all(m == sum(range(1, world + 1)))

    # Large enough that the cost model picks ring rather than doubling.
    big = torch.full((1 << 20,), float(rank))
    dist.all_reduce(big)
    assert torch.all(big == sum(range(world)))

    flat = torch.zeros(3 * world, dtype=torch.int64)
    dist.all_gather_into_tensor(flat, torch.full((3,), rank, dtype=torch.int64))
    assert torch.equal(flat, torch.arange(world).repeat_interleave(3))

    out = torch.zeros(4)
    dist.reduce_scatter_tensor(out, torch.arange(4 * world, dtype=torch.float32) + rank)
    expected = torch.arange(4 * rank, 4 * rank + 4, dtype=torch.float32) * world + sum(range(world))
    assert torch.equal(out, expected), (out, expected)

    send = torch.tensor([rank * 10 + d for d in range(world) for _ in range(2)], dtype=torch.float32)
    recv = torch.zeros_like(send)
    dist.all_to_all_single(recv, send)
    assert torch.equal(recv, torch.tensor([s * 10 + rank for s in range(world) for _ in range(2)],
                                          dtype=torch.float32)), recv

    b = torch.full((5,), float(rank))
    dist.broadcast(b, src=1)
    assert torch.all(b == 1)

    outs = [torch.zeros(3) for _ in range(world)]
    dist.all_gather(outs, torch.full((3,), float(rank)))
    assert all(torch.all(o == r) for r, o in enumerate(outs))

    # Async: the call returns before the work is done; the future completes it.
    t = torch.ones(1000)
    work = dist.all_reduce(t, async_op=True)
    fut = work.get_future().then(lambda f: f.value()[0] * 2)
    assert torch.all(fut.wait() == 2 * world)
    work.wait()

    try:
        dist.all_reduce(torch.ones(2, dtype=torch.float16))
        raise AssertionError("float16 should be rejected")
    except RuntimeError as e:
        assert "unsupported dtype" in str(e)

    dist.barrier()
    dist.destroy_process_group()


def train(rank, world, port, backend, out):
    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Linear(64, 4))
    # bucket_cap_mb tiny: several buckets per step, all in flight at once.
    ddp = nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.001)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(rank)
    for _ in range(5):
        x, y = torch.randn(16, 20, generator=g), torch.randint(0, 4, (16,), generator=g)
        opt.zero_grad()
        nn.functional.cross_entropy(ddp(x), y).backward()
        opt.step()
    params = torch.cat([p.detach().flatten() for p in model.parameters()])
    gathered = [torch.zeros_like(params) for _ in range(world)]
    dist.all_gather(gathered, params)
    if rank == 0:
        torch.save(gathered, out)
    dist.destroy_process_group()


def powersgd(rank, world, port):
    # PowerSGD's hook calls .wait() on a new all-reduce from inside a future
    # callback. If callbacks ran on a progress thread, that thread would wait
    # on work queued behind itself: a deadlock (found in M5).
    from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as psgd

    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = nn.parallel.DistributedDataParallel(nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4)))
    state = psgd.PowerSGDState(process_group=None, matrix_approximation_rank=2, start_powerSGD_iter=2)
    model.register_comm_hook(state, psgd.powerSGD_hook)
    for _ in range(6):
        nn.functional.mse_loss(model(torch.randn(8, 64)), torch.randn(8, 4)).backward()
    dist.destroy_process_group()


def concurrent(rank, world, port):
    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    # Two async all-reduces on the same tensor land on different streams;
    # the second must still see the first's result.
    t = torch.ones(1000)
    w1 = dist.all_reduce(t, async_op=True)
    w2 = dist.all_reduce(t, async_op=True)
    w1.wait()
    w2.wait()
    assert torch.all(t == world * world), t[:3]
    # Many independent ones in flight at once.
    ts = [torch.full((5000,), float(i)) for i in range(16)]
    works = [dist.all_reduce(x, async_op=True) for x in ts]
    for w in works:
        w.wait()
    assert all(torch.all(x == i * world) for i, x in enumerate(ts))
    dist.barrier()
    dist.destroy_process_group()


def rendezvous_host(rank, world, port):
    # MASTER_ADDR names the store's host, not necessarily ringlink's rank 0:
    # point it somewhere unreachable and use a subgroup without global
    # rank 0. Rendezvous must use the host rank 0 published in the store.
    os.environ["MASTER_ADDR"] = "192.0.2.1"  # TEST-NET-1, never routable
    os.environ["RINGLINK_CONNECT_TIMEOUT_MS"] = "5000"
    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    sub = dist.new_group([1, 2])
    if rank in (1, 2):
        t = torch.ones(10)
        dist.all_reduce(t, group=sub)
        assert torch.all(t == 2)
    dist.barrier()
    dist.destroy_process_group()


def callback_order(rank, world, port, ordered):
    # Two collectives issued from completion callbacks, deliberately in
    # opposite orders on different ranks (as PowerSGD's callbacks do by
    # accident when buckets finish at different times on different ranks).
    # Without ordering the ranks run mismatched collectives; with
    # RINGLINK_ORDER=negotiate they agree on an order by logical id.
    import time

    if ordered:
        os.environ["RINGLINK_ORDER"] = "negotiate"
    os.environ["RINGLINK_TIMEOUT_MS"] = "5000"
    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    late = 0 if rank == 0 else 1  # rank 0 delays child 0, the others child 1

    def child(i, n):
        def cb(_):
            if i == late:
                time.sleep(0.3)
            t = torch.full((n,), float(rank + 1))
            dist.all_reduce(t)  # issued from inside a completion callback
            return t
        return cb

    a, b = torch.ones(10), torch.ones(20)
    fa = dist.all_reduce(a, async_op=True).get_future().then(child(0, 3))
    fb = dist.all_reduce(b, async_op=True).get_future().then(child(1, 5))
    expected = float(sum(range(1, world + 1)))
    assert torch.all(fa.wait() == expected) and torch.all(fb.wait() == expected)
    dist.barrier()
    dist.destroy_process_group()


def powersgd_many_buckets(rank, world, port):
    # The case that fails on Gloo (and on ringlink without ordering):
    # PowerSGD issues collectives from callbacks of several buckets at once.
    from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as psgd

    os.environ["RINGLINK_ORDER"] = "negotiate"
    dist.init_process_group("ringlink", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
    model = nn.parallel.DistributedDataParallel(net, bucket_cap_mb=0.01)  # one bucket per layer
    state = psgd.PowerSGDState(process_group=None, matrix_approximation_rank=2, start_powerSGD_iter=2,
                               min_compression_rate=0.5)
    model.register_comm_hook(state, psgd.powerSGD_hook)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(rank)
    for _ in range(8):
        opt.zero_grad()
        nn.functional.mse_loss(model(torch.randn(16, 64, generator=g)), torch.randn(16, 4, generator=g)).backward()
        opt.step()
    params = torch.cat([p.detach().flatten() for p in net.parameters()])
    gathered = [torch.zeros_like(params) for _ in range(world)]
    dist.all_gather(gathered, params)
    assert all(torch.equal(gathered[0], p) for p in gathered[1:]), "replicas diverged"
    dist.destroy_process_group()


def fsdp(rank, world, port, backend, out):
    # FSDP (v1) shards parameters, gathers them per layer for forward and
    # backward, and reduce-scatters gradients.
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
    model = FSDP(net, device_id=torch.device("cpu"), use_orig_params=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(rank)
    for _ in range(5):
        opt.zero_grad()
        nn.functional.mse_loss(model(torch.randn(8, 32, generator=g)), torch.randn(8, 4, generator=g)).backward()
        opt.step()
    with FSDP.summon_full_params(model):
        params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    if rank == 0:
        torch.save(params, out)
    dist.destroy_process_group()


def main():
    tmp = os.environ.get("TMPDIR", "/tmp")
    got = {}
    for backend in ("ringlink", "gloo"):
        path = os.path.join(tmp, f"ringlink_fsdp_{backend}_{os.getpid()}.pt")
        mp.spawn(fsdp, args=(WORLD, free_port(), backend, path), nprocs=WORLD)
        got[backend] = torch.load(path, weights_only=True)
        os.remove(path)
    diff = (got["ringlink"] - got["gloo"]).abs().max().item()
    assert torch.allclose(got["ringlink"], got["gloo"], atol=1e-5), diff
    print(f"fsdp: matches gloo (max difference {diff:.1e})")
    mp.spawn(powersgd_many_buckets, args=(WORLD, free_port()), nprocs=WORLD)
    print("powersgd with many buckets, negotiated: ok")
    mp.spawn(callback_order, args=(WORLD, free_port(), True), nprocs=WORLD)
    print("callback-issued collectives in different orders, negotiated: ok")
    mp.spawn(rendezvous_host, args=(WORLD, free_port()), nprocs=WORLD)
    print("rendezvous via store host, subgroup: ok")
    mp.spawn(powersgd, args=(WORLD, free_port()), nprocs=WORLD)
    print("powersgd hook: ok")
    mp.spawn(concurrent, args=(WORLD, free_port()), nprocs=WORLD)
    print("concurrent async: ok")
    mp.spawn(collectives, args=(WORLD, free_port()), nprocs=WORLD)
    print("collectives: ok")

    tmp = os.environ.get("TMPDIR", "/tmp")
    results = {}
    for backend in ("ringlink", "gloo"):
        path = os.path.join(tmp, f"ringlink_ddp_{backend}_{os.getpid()}.pt")
        mp.spawn(train, args=(WORLD, free_port(), backend, path), nprocs=WORLD)
        results[backend] = torch.load(path, weights_only=True)
        os.remove(path)
    rl, gl = results["ringlink"], results["gloo"]
    # Replicas must agree to the bit, or they drift apart.
    assert all(torch.equal(rl[0], p) for p in rl[1:]), "ringlink replicas diverged"
    # Same training as Gloo, up to float summation order.
    diff = (rl[0] - gl[0]).abs().max().item()
    assert torch.allclose(rl[0], gl[0], atol=1e-5), f"DDP on ringlink differs from gloo by {diff}"
    print(f"ddp: replicas identical; max difference from gloo {diff:.2e}")


if __name__ == "__main__":
    main()
    sys.exit(0)
