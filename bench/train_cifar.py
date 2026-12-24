#!/usr/bin/env python3
"""Data-parallel CIFAR-10 training with an unchanged DDP script; only the
backend name differs between runs.

Env: RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT (torchrun names) and
  BACKEND     ringlink | gloo                 (default ringlink)
  EPOCHS      full passes over the data       (default 1)
  MAX_STEPS   stop early, for throughput runs (default: no limit)
  GLOBAL_BATCH images per step across all ranks (default 256)
  DATA        CIFAR-10 directory              (default results/data)
  CSV         append a result row here        (optional)
  BUCKET_MB   DDP gradient bucket size        (default 25, DDP's own)
  HOOK        none | noop | powersgd          (default none)
              noop skips communication entirely: the no-network upper bound.
  RINGLINK_SYNC=1 makes ringlink collectives block (no overlap).

The global batch stays fixed, so 1, 4 and 8 ranks train the same model
with the same hyperparameters, and accuracy is directly comparable.
"""
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
import torchvision.transforms as T

import ringlink  # noqa: F401

backend = os.environ.get("BACKEND", "ringlink")
epochs = int(os.environ.get("EPOCHS", "1"))
max_steps = int(os.environ.get("MAX_STEPS", "0")) or None
global_batch = int(os.environ.get("GLOBAL_BATCH", "256"))
data_dir = os.environ.get("DATA", "results/data")

os.environ.setdefault("GLOO_SOCKET_IFNAME", "eth0" if os.path.exists("/sys/class/net/eth0") else "lo")
dist.init_process_group(backend)
rank, world = dist.get_rank(), dist.get_world_size()
torch.set_num_threads(1)  # one core per rank, the same for both backends
torch.manual_seed(0)


def cnn():
    # ~2.2M parameters: ~9 MB of gradients per step, enough for communication
    # to matter on a 1 Gbit/s link next to one core's compute.
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, 10),
    )


norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
train_set = torchvision.datasets.CIFAR10(
    data_dir, train=True, transform=T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
test_set = torchvision.datasets.CIFAR10(data_dir, train=False, transform=T.Compose([T.ToTensor(), norm]))
sampler = torch.utils.data.distributed.DistributedSampler(train_set, world, rank, seed=0)
loader = torch.utils.data.DataLoader(train_set, batch_size=global_batch // world, sampler=sampler, drop_last=True)

bucket_mb = float(os.environ.get("BUCKET_MB", "25"))
hook = os.environ.get("HOOK", "none")
model = nn.parallel.DistributedDataParallel(cnn(), bucket_cap_mb=bucket_mb)
if hook == "noop":
    def noop(_, bucket):
        fut = torch.futures.Future()
        fut.set_result(bucket.buffer())
        return fut
    model.register_comm_hook(None, noop)
elif hook == "powersgd":
    from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as psgd
    state = psgd.PowerSGDState(process_group=None, matrix_approximation_rank=2, start_powerSGD_iter=2)
    model.register_comm_hook(state, psgd.powerSGD_hook)
elif hook != "none":
    raise SystemExit(f"unknown HOOK {hook}")
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
loss_fn = nn.CrossEntropyLoss()

step, timed_images, timed_seconds, step_times = 0, 0, 0.0, []
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    model.train()
    for x, y in loader:
        start = time.perf_counter()
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        elapsed = time.perf_counter() - start
        step += 1
        if step > 5:  # skip warm-up steps
            timed_images += x.shape[0] * world
            timed_seconds += elapsed
            step_times.append(elapsed)
        if max_steps and step >= max_steps:
            break
    if max_steps and step >= max_steps:
        break

# Throughput and step time as the slowest rank saw them.
t = torch.tensor([timed_seconds])
dist.all_reduce(t, op=dist.ReduceOp.MAX)
images_per_s = timed_images / t.item() if t.item() else 0.0
step_ms = sorted(step_times)[len(step_times) // 2] * 1e3 if step_times else 0.0

accuracy = float("nan")
if rank == 0:
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(test_set, batch_size=500):
            correct += (model.module(x).argmax(1) == y).sum().item()
    accuracy = correct / len(test_set)
    mode = "sync" if os.environ.get("RINGLINK_SYNC") == "1" else "async"
    print(f"backend={backend} mode={mode} hook={hook} bucket_mb={bucket_mb:g} world={world} steps={step} "
          f"images/s={images_per_s:.1f} median_step_ms={step_ms:.1f} test_acc={accuracy:.4f}")
    if os.environ.get("CSV"):
        new = not os.path.exists(os.environ["CSV"])
        with open(os.environ["CSV"], "a") as f:
            if new:
                f.write("backend,mode,hook,bucket_mb,world,steps,images_per_s,median_step_ms,test_acc\n")
            f.write(f"{backend},{mode},{hook},{bucket_mb:g},{world},{step},{images_per_s:.1f},{step_ms:.1f},{accuracy:.4f}\n")
dist.barrier()
dist.destroy_process_group()
