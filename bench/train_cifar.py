#!/usr/bin/env python3
"""Data-parallel CIFAR-10 training with an unchanged DDP script; only the
backend name differs between runs.

Env: RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT (torchrun names) and
  BACKEND     ringlink | gloo                 (default ringlink)
  EPOCHS      full passes over the data       (default 1)
  MAX_STEPS   stop early, for throughput runs (default: no limit)
  DATA        CIFAR-10 directory              (default results/data)
  CSV         append a result row here        (optional)
  MODEL       cnn | vit                       (default cnn)
  LORA        rank r: freeze the ViT, train rank-r adapters on its
              attention and the classifier (default 0: full training)
  BUCKET_MB   DDP gradient bucket size        (default 25, DDP's own)
  FSDP=1      shard with FullyShardedDataParallel (v1) instead of DDP
  HOOK        none | noop | fp16 | powersgd   (default none)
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
global_batch = 256  # images per step across all ranks, whatever the world size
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


class LoRALinear(nn.Module):
    """A frozen Linear plus a trainable low-rank update B @ A (Hu et al.,
    2021). Only A and B get gradients, so DDP all-reduces r*(in+out)
    numbers per layer instead of in*out. B starts at zero: training starts
    from the base model exactly."""

    def __init__(self, base, r, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(r, base.in_features) / r)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = nn.functional.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


def vit(dim=192, depth=6, heads=3):
    # ~2.7M parameters, ~11 MB of gradients per step when fully trained.
    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, dim, 4, stride=4)  # 8x8 patches of 4x4 pixels
            self.pos = nn.Parameter(torch.zeros(1, 64, dim))
            self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 10))

        def forward(self, x):
            x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
            return self.head(self.blocks(x).mean(1))

    return ViT()


def with_lora(model, r):
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        blk.qkv, blk.proj = LoRALinear(blk.qkv, r), LoRALinear(blk.proj, r)
    model.head.requires_grad_(True)
    return model


norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
train_set = torchvision.datasets.CIFAR10(
    data_dir, train=True, transform=T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
test_set = torchvision.datasets.CIFAR10(data_dir, train=False, transform=T.Compose([T.ToTensor(), norm]))
sampler = torch.utils.data.distributed.DistributedSampler(train_set, world, rank, seed=0)
loader = torch.utils.data.DataLoader(train_set, batch_size=global_batch // world, sampler=sampler, drop_last=True)

bucket_mb = float(os.environ.get("BUCKET_MB", "25"))
hook = os.environ.get("HOOK", "none")
model_name, lora = os.environ.get("MODEL", "cnn"), int(os.environ.get("LORA", "0"))
net = cnn() if model_name == "cnn" else vit()
if lora:
    net = with_lora(net, lora)
grad_bytes = 4 * sum(p.numel() for p in net.parameters() if p.requires_grad)
if os.environ.get("FSDP") == "1":
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    # One FSDP unit per conv/linear layer: per-layer all-gathers and
    # reduce-scatters, the small-message pattern sharded training produces.
    model = FSDP(net, device_id=torch.device("cpu"), use_orig_params=True,
                 auto_wrap_policy=ModuleWrapPolicy({nn.Conv2d, nn.Linear}))
else:
    model = nn.parallel.DistributedDataParallel(net, bucket_cap_mb=bucket_mb)
if hook == "noop":
    def noop(_, bucket):
        fut = torch.futures.Future()
        fut.set_result(bucket.buffer())
        return fut
    model.register_comm_hook(None, noop)
elif hook == "fp16":
    # PyTorch's stock compression hook: gradients cast to fp16 for the
    # all-reduce. The Gloo baseline for ringlink's RINGLINK_COMPRESS=bf16.
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
    model.register_comm_hook(None, default_hooks.fp16_compress_hook)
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
model.eval()  # every rank evaluates: FSDP's forward is itself collective
correct = 0
with torch.no_grad():
    for x, y in torch.utils.data.DataLoader(test_set, batch_size=500):
        correct += (model(x).argmax(1) == y).sum().item()
accuracy = correct / len(test_set)
if rank == 0:
    mode = "sync" if os.environ.get("RINGLINK_SYNC") == "1" else "async"
    if backend == "ringlink" and os.environ.get("RINGLINK_COMPRESS") == "bf16":
        mode += "+bf16"
    print(f"backend={backend} mode={mode} hook={hook} model={model_name} lora={lora} grad_MB={grad_bytes / 1e6:.2f} "
          f"bucket_mb={bucket_mb:g} world={world} steps={step} "
          f"images/s={images_per_s:.1f} median_step_ms={step_ms:.1f} test_acc={accuracy:.4f}")
    if os.environ.get("CSV"):
        new = not os.path.exists(os.environ["CSV"])
        with open(os.environ["CSV"], "a") as f:
            if new:
                f.write("backend,mode,hook,model,lora,grad_MB,bucket_mb,world,steps,images_per_s,median_step_ms,test_acc\n")
            f.write(f"{backend},{mode},{hook},{model_name},{lora},{grad_bytes / 1e6:.2f},{bucket_mb:g},{world},{step},"
                    f"{images_per_s:.1f},{step_ms:.1f},{accuracy:.4f}\n")
dist.barrier()
dist.destroy_process_group()
