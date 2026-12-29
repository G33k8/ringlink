#!/usr/bin/env python3
"""DiLoCo / FedAvg over ringlink's elastic all-reduce, CIFAR-10 CNN.

Each worker takes H local optimizer steps, then all workers average their
"pseudo-gradient" (global weights minus local weights) with one all-reduce
and apply it with an outer optimizer (Douillard et al., 2023):

  OUTER=diloco   outer Nesterov SGD, lr 0.7, momentum 0.9; inner AdamW
  OUTER=fedavg   outer SGD lr 1.0, no momentum: plain federated averaging;
                 inner SGD. NONIID=1 gives each worker two classes.
  OUTER=sync     H=1, inner SGD, outer lr 1.0: averaging every step, i.e.
                 synchronous data parallel, the baseline

The elastic layer keeps the global weights, outer momentum and step
counter identical on every worker; a worker that dies is dropped and a
restarted one is let in at the next outer step. RECOVERY=restart instead
exits on any failure (for scripts/elastic.sh to restart every worker from
the last checkpoint, as torchrun would).

Env: COORD host:port, OUTER, H, OUTER_STEPS, NONIID, RECOVERY, DATA, CSV
"""
import os
import socket
import sys
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from ringlink.elastic import Elastic, Reconfigured

outer_mode = os.environ.get("OUTER", "diloco")
H = 1 if outer_mode == "sync" else int(os.environ.get("H", "20"))
outer_steps = int(os.environ.get("OUTER_STEPS", "20"))
noniid = os.environ.get("NONIID") == "1"
restart_mode = os.environ.get("RECOVERY") == "restart"
data_dir = os.environ.get("DATA", "results/data")
ckpt = "results/diloco_ckpt.pt"
torch.set_num_threads(1)
torch.manual_seed(0)
host = socket.gethostname()
worker_index = int("".join(c for c in host if c.isdigit()) or "0")


def cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, 10),
    )  # GroupNorm: no running statistics, so the weights are the whole state


norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
train = torchvision.datasets.CIFAR10(data_dir, train=True,
                                     transform=T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                                                          T.ToTensor(), norm]))
if noniid:  # two classes per worker, as in federated-learning benchmarks
    mine = {(2 * worker_index) % 10, (2 * worker_index + 1) % 10}
    train = torch.utils.data.Subset(train, [i for i, y in enumerate(train.targets) if y in mine])
loader = torch.utils.data.DataLoader(train, batch_size=32, shuffle=True,
                                     generator=torch.Generator().manual_seed(worker_index), drop_last=True)
batches = iter(loader)


def next_batch():
    global batches
    try:
        return next(batches)
    except StopIteration:
        batches = iter(loader)
        return next(batches)


model = cnn()
params = list(model.parameters())
flat_global = torch.cat([p.detach().flatten() for p in params])   # the shared weights
momentum = torch.zeros_like(flat_global)
step = torch.zeros(1, dtype=torch.int64)
state = [flat_global, momentum, step]
if restart_mode and os.path.exists(ckpt):
    saved = torch.load(ckpt, weights_only=True)
    for t, s in zip(state, saved):
        t.copy_(s)

el = Elastic(os.environ.get("COORD", "coord:29400"), member_id=host,
             timeout_ms=int(os.environ.get("RINGLINK_TIMEOUT_MS", "10000")), state=state)


def load_global():
    # A copy: vector_to_parameters makes the parameters views of its input,
    # so local training would otherwise write straight into the shared weights.
    torch.nn.utils.vector_to_parameters(flat_global.clone(), params)


inner = (torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01) if outer_mode == "diloco"
         else torch.optim.SGD(params, lr=0.05, momentum=0.0))
loss_fn = nn.CrossEntropyLoss()
log = []
start = time.time()
lost = 0
while step.item() < outer_steps or not el.finish(state):
    if step.item() >= outer_steps:
        continue  # finish() re-formed the group; state may have rolled back
    load_global()
    t0 = time.time()
    for _ in range(H):
        x, y = next_batch()
        inner.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        inner.step()
    compute = time.time() - t0
    delta = flat_global - torch.nn.utils.parameters_to_vector(params).detach()  # pseudo-gradient
    t1 = time.time()
    try:
        el.allreduce(delta, state)
    except Reconfigured:
        lost += 1
        if restart_mode:
            sys.exit(1)
        continue  # this outer step is dropped; the group re-shared its state
    comm = time.time() - t1
    delta /= el.world
    if outer_mode == "diloco":  # Nesterov momentum
        momentum.mul_(0.9).add_(delta)
        flat_global.sub_(0.7 * (delta + 0.9 * momentum))
    else:
        flat_global.sub_(delta)
    step += 1
    log.append((step.item(), time.time() - start, el.world, compute, comm, loss.item()))
    if el.rank == 0:
        print(f"step {step.item()} world {el.world} loss {loss.item():.3f} compute {compute:.2f}s comm {comm:.2f}s",
              flush=True)
        if restart_mode:
            torch.save([t.clone() for t in state], ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    try:
        el.sync(state)
    except RuntimeError:
        if restart_mode:
            sys.exit(1)

elapsed = time.time() - start  # training only; evaluation below is not counted
load_global()
checksum = float(flat_global.double().sum())
accuracy = float("nan")
if el.rank == 0:
    model.eval()
    test = torchvision.datasets.CIFAR10(data_dir, train=False, transform=T.Compose([T.ToTensor(), norm]))
    with torch.no_grad():
        correct = sum((model(x).argmax(1) == y).sum().item() for x, y in torch.utils.data.DataLoader(test, 1000))
    accuracy = correct / len(test)
print(f"done outer={outer_mode} H={H} noniid={int(noniid)} steps={step.item()} world={el.world} "
      f"elapsed={elapsed:.1f}s lost_outer_steps={lost} test_acc={accuracy:.4f} checksum={checksum:.6f} "
      f"reconfigs={[(e, w, round(s, 2)) for e, w, s in el.reconfigurations]} "
      f"breakdown={[tuple(round(x, 2) for x in b) for b in el.breakdown]}", flush=True)
with open(f"results/diloco_{host}.txt", "w") as f:
    f.write(f"{checksum:.6f} {elapsed:.1f} {accuracy:.4f}\n")
