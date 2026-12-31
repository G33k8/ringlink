# ringlink

A collective communication library in C++20: the layer that averages
gradients across machines during distributed training. It implements the
transport and collectives from scratch over TCP and plugs into PyTorch as a
distributed backend, benchmarked against Gloo.

**In 30 seconds.** In data-parallel training every machine holds the same
model and trains on different data. After each step the machines must
average their gradients (about 100 MB for ResNet-50) so the copies stay
identical. Sending everything to one machine jams its link; *ring
all-reduce* instead passes chunks around a circle so every link is busy at
once and each machine sends about twice its data, however many machines
there are. ringlink is that machinery.

## Highlights

Measured on an emulated 8-node cluster (Docker, 1 Gbit/s links shaped with
`tc netem`), against PyTorch's Gloo backend under identical conditions:

- **10× lower latency than Gloo for small all-reduces and all-gathers**
  (20× for reduce-scatter): every transfer goes out at once over the full
  mesh, and a calibrated rule switches to the ring for large messages.
  Mixture-of-experts layers run **5× faster** at small token counts.
- **Same bandwidth as Gloo for large ones** (both at the ceiling), and
  **6% higher DDP training throughput** on CIFAR-10 with two
  communication streams.
- **Survives node failures without restarting**: training carries on with
  the survivors and restarted nodes rejoin, losing 2.3× less time per
  failure than restarting from a checkpoint, with bit-identical replicas.
- **PowerSGD with many buckets works** (15 of 16 runs) where Gloo fails
  every run, by agreeing on collective order with logical ids.
- **22% shorter training steps** from overlapping communication with
  backpropagation; **+57%** with PowerSGD compression; built-in bf16
  compression trains **17% faster than Gloo with PyTorch's fp16 hook**;
  int8 with error feedback trains 36% faster than uncompressed.
- **Slow links no longer pace the job**: ringlink finds nodes with slow
  uplinks or downlinks, re-checks as links change, and sends those nodes'
  data over them only once each way: 1.7× faster all-reduce with one or
  two 4× slower links, 1.5× with a 2× slower one; DDP training 31% faster
  (38% over Gloo).
- **≤46 ms** for every surviving node to detect a crashed one.
- Bugs found and fixed along the way: a deadlock with PowerSGD and
  signed-overflow UB caught by UBSan (both now covered by tests), and a
  calibration that measured the wrong thing (caught by checking the cost
  model's predictions against measurements).

Visual explainer: [`docs/index.html`](docs/index.html) (an animated ring
all-reduce). Design and invariants: [`DESIGN.md`](DESIGN.md).

## Status

| Milestone | What | State |
| --- | --- | --- |
| M1 | Transport: rendezvous, TCP mesh, framed non-blocking messaging, emulated cluster | done |
| M2 | Ring all-reduce, all-gather, reduce-scatter, broadcast, barrier | done |
| M3 | Pipelining, recursive doubling, cost-model algorithm selection | done |
| M3b | Profile-driven optimization, head-to-head vs Gloo at 1 and 10 Gbit/s | done |
| M4 | PyTorch backend, DDP training vs Gloo | done |
| M5 | Async progress, communication/computation overlap | done |
| M6 | Failure detection, slow and lossy links | done |
| M7 | Write-up, design doc, interactive visualization | done (real-machine reruns: todo) |
| M8 | bf16 compression on the wire; LoRA vs full training | done |
| M9 | Logical-id ordering for collectives issued from callbacks; deterministic mode | done |
| M10 | Elastic membership: keep training when a node dies; DiLoCo and FedAvg over an emulated WAN | done |
| M11 | int8 all-reduce, quantized once per owner, with error feedback | done |
| M12 | Latency-optimal all-gather, reduce-scatter and all-to-all; FSDP and mixture-of-experts | done |
| M13 | All-reduce that finds slow links and routes around them | done |

## Architecture (M1)

```
 ┌──────────────── Transport ────────────────┐
 │ rendezvous  →  full TCP mesh  →  sendrecv  │
 │ (rank 0)       (handshake)      (poll)     │
 └────────────────────────────────────────────┘
```

**Rendezvous.** Every rank opens a listener on a free port and reports it
to rank 0 (`MASTER_ADDR:MASTER_PORT`, the same variables torchrun uses).
Rank 0 sends everyone the full address table. Each rank then connects to
every lower rank and accepts every higher one, so each pair has exactly one
connection and there is no ordering deadlock.

**Handshake.** Both sides of every connection exchange a `Hello` (magic
number, protocol version, job ID, rank). A process from another job, an old
build, or something that is not ringlink at all is refused at connect time
instead of corrupting a collective later.

**Framing.** Every message is a 16-byte header (tag, length) plus payload.
The receiver always knows how many bytes it expects, so a header that
disagrees is an immediate error, and the wire length is never trusted to
size an allocation.

**`sendrecv`, the core primitive.** A ring step sends to the right
neighbour while receiving from the left. If every rank instead did a
blocking send then a recv, a large message would fill the kernel socket
buffers and every rank would wait on its neighbour forever. `sendrecv`
keeps both sockets non-blocking and moves whichever side can make progress,
sleeping in `poll` on just those one or two sockets only when neither can.

**Every wait has a deadline.** A silent or dead peer produces an error
naming the peer, never a hang.

### Design decisions

| Decision | Alternatives | Why |
| --- | --- | --- |
| `poll()` on the call's one or two sockets | One epoll set holding every peer (the first version) | Review found that level-triggered epoll reports hangups on registered sockets even with no interest set: a reset connection to an uninvolved peer made waits spin at 100% CPU and skip their deadline (a 500 ms timeout fired after 4.8 s). Watching only the sockets in use cannot have that bug, and is ~20 lines shorter. Regression test included. |
| Header read separately before payload | One `readv` into header + buffer | A mismatched frame never writes into the caller's buffer. |
| `sendmsg` with two iovecs | Copy header + payload into one buffer | Header and payload leave in one syscall with no extra copy. |
| `TCP_NODELAY` | Nagle on | Nagle holds small frames waiting for an ACK and adds milliseconds to small collectives. |
| Kernel socket-buffer autotuning | Fixed `SO_SNDBUF` | Setting the size disables autotuning; revisit if measurements show buffer-limited throughput. |
| Pick the algorithm from a calibrated cost model | Fixed size thresholds (Open MPI's default) | Thresholds tuned on one network are wrong on another; the model adapts and its predictions can be checked against measurements. |
| Agree on the model by all-reduce (max) | Each rank uses its own measurement | Different measurements could make ranks choose different algorithms for the same call. |
| Calibrate by pairwise ping-pong | Ring neighbour exchange | The ring loop pipelines and measured 10 µs on a 113 µs link. |
| Two communication streams, round-robin by call count | One progress thread; streams chosen by tensor address | One thread serialised DDP's buckets and lost to Gloo by 4%. Addresses differ between ranks, call order does not. |
| Complete futures off the progress thread | Complete inline | Inline completion runs user callbacks on the progress thread; PowerSGD's callbacks wait on new collectives and deadlocked it. |
| Abort (shut down every socket) on the first failure | Let each rank time out | One rank's detection reaches the whole job in ~2 ms instead of one timeout per hop. |
| Separate connect and per-collective timeouts | One timeout | A 2 s collective deadline killed startup of 8 containers that start ~4 s apart. |
| Compress inside the ring (bf16, owner rounds its own chunk) | PyTorch's fp16 hook; bf16 without owner rounding | Works for any model without hooks and converts per segment; owner rounding keeps ranks bit-identical | +17% over Gloo + fp16 hook; bitwise test fails without the rounding |
| Negotiate execution order by logical id (opt-in) | Complete futures in issue order (NCCL's behaviour); per-signature matching | Futures can't complete before the data arrives on a CPU; matching by tensor shape could pair two different same-shaped buckets | PowerSGD multi-bucket: 15/16 runs vs Gloo 0/10 |
| Elastic layer outside torch.distributed, with a coordinator process | Shrink the c10d process group | A process group's size is fixed for its lifetime; DiLoCo needs only one all-reduce per outer step |
| Only the current group may form the next one | Close any round after a timeout | The timeout version split 8 workers into two independent groups |
| Coordinator hands the group one cost model | Each rank reuses its own or calibrates | Calibration is a collective; mixed choices deadlocked |
| Compare state hashes on every reconfiguration | Trust survivors to agree | A collective that completes on only some ranks left survivors one step apart |
| int8 quantized once at each chunk's owner | Quantize the partial sum at every ring hop (as bf16 does) | Per-hop rounding compounds over p-1 hops at int8 precision | Ranks bit-identical; error within p half-steps |
| Error feedback on by default | Off (9% faster) | A value that always rounds to zero is lost every call without it | Unit test: error 0.9 without, < 0.02 with |
| Trusted-network threat model | TLS, peer auth | Same as NCCL and Gloo: training clusters run on a private network. Messages are still validated. |

## Collectives (M2)

```
 ┌──────────────── Communicator ──────────────────┐
 │ allreduce  reduce_scatter  allgather  broadcast │
 │ barrier    tag check       flight recorder      │
 └───────────────────────┬─────────────────────────┘
                         │ sendrecv
 ┌───────────────────────┴─────────────────────────┐
 │                    Transport                     │
 └──────────────────────────────────────────────────┘
```

```cpp
ringlink::Communicator c(ringlink::Options::from_env());
c.allreduce(grads.data(), grads.size(), DataType::f32, ReduceOp::sum);
```

Data types f32, f64, i32, i64; reductions sum, max, min.

**Ring all-reduce = reduce-scatter + all-gather.** The buffer is cut into
one chunk per rank. *Reduce-scatter:* for p-1 steps every rank sends one
chunk to its right neighbour and adds the chunk arriving from its left into
its own copy; afterwards rank r holds the complete sum for chunk r.
*All-gather:* for p-1 more steps the finished chunks travel round the ring,
landing directly in place, until everyone has all of them. Each rank sends
2(p-1)/p of the buffer in total, the minimum possible, and every link is
busy at every step. The cost is latency: 2(p-1) sequential steps.

Counts need not divide by the world size (chunk i is
`[count*i/p, count*(i+1)/p)`), and a chunk may be empty.

**Broadcast** is a pipelined chain root → root+1 → … in 1 MB segments: a
middle rank forwards segment k-1 while receiving segment k, so for large
messages all links stream at once.

**Barrier** is a one-element all-reduce: no rank can finish its last ring
step until every rank has entered.

**Every rank agrees to the bit.** Each chunk is summed once, along one path,
then copied; ranks never re-add in different orders. A test checks
bitwise-identical results from random floats, because replicas that differ
in the last bit drift apart over a training run.

**Mismatch detection.** Every frame's tag encodes (sequence number,
operation, dtype). If rank 0 calls allreduce while rank 1 calls allgather,
or the counts differ, both fail at once with an error naming both sides
(`rank 1 is in allgather #0 (f32) but rank 0 sent allreduce #0 (f32)`).
Mismatched calls, not slowness, are the usual cause of hung collectives in
production.

**Flight recorder.** Each communicator keeps its last 64 collectives
(sequence number, op, dtype, count, state). On failure it prints them, so
dumps from every rank show exactly where they diverged. After a failure the
communicator refuses further work: stream positions are unknown, and
silently continuing could mix data from different collectives.

**Integer overflow.** Integer sums wrap (two's complement), as in NCCL and
PyTorch, computed as unsigned so they are defined behaviour. UBSan caught
the original signed-overflow version.

## Choosing the algorithm (M3)

Ring is bandwidth-optimal but needs 2(p-1) sequential steps, so for small
messages it is all latency. **Recursive doubling** needs only log₂p steps:
in step k every rank swaps its whole buffer with the rank whose id differs
in bit k, and adds. It sends more bytes (n·log₂p instead of 2n(p-1)/p), so
it loses once the message is big. Neither wins everywhere, so ringlink
picks per call.

**Cost model.** Sending n bytes costs α + nβ, reducing them nγ (Hockney's
model, as used for MPICH's algorithm selection by Thakur, Rabenseifner &
Gropp, 2005):

| | latency | bandwidth | reduction |
| --- | --- | --- | --- |
| ring | 2(p-1)·α | 2·(p-1)/p · nβ | (p-1)/p · nγ |
| recursive doubling | log₂p · α | log₂p · nβ | log₂p · nγ |

At startup ranks measure α and β by ping-pong in pairs and γ by timing a
local reduction, then take the maximum across ranks with a tiny
all-reduce. Every rank therefore holds the same model and makes the same
choice for the same size, which is required: two ranks running different
algorithms would deadlock or exchange garbage (the tag check would catch
it). `RINGLINK_ALGO=ring|rd` overrides the choice. (M12 later measured an
all-at-once variant that beats recursive doubling; `auto` now picks
between that and the ring.)

**Non-power-of-two worlds** (MPICH's scheme). With p₂ the largest power of
two ≤ p and rem = p − p₂, the first 2·rem ranks pair up: each even one
hands its data to its odd neighbour and sits out, the remaining p₂ ranks
run the doubling, and the odd ranks hand the result back. Tests cover
p = 3, 5, 6 and check that ranks still agree to the bit: partners compute
a+b and b+a, which IEEE addition makes identical.

**Pipelining.** The ring moves each chunk in segments
(`RINGLINK_SEGMENT_BYTES`, default 256 KB): while one segment is added, the
kernel keeps sending the queued one and receiving the next into the socket
buffer.

**Tracing.** `RINGLINK_TRACE=results/trace` writes a Chrome-trace file per
rank with a span for every collective, algorithm, `sendrecv` and `reduce`;
`scripts/merge_traces.py results/trace` merges them into one timeline for
ui.perfetto.dev. All containers share the host's monotonic clock, so ranks
line up.

### M3 results

8 ranks, 1 Gbit/s, 100 µs. Calibrated model: **α = 112.6 µs,
β = 8.54 ns/B (0.117 GB/s), γ = 0.044 ns/B.**

| Size | ring | recursive doubling | auto picks | auto time | model's prediction |
| --- | --- | --- | --- | --- | --- |
| 1 KB | 1.98 ms | 0.46 ms | rd | 0.47 ms | 0.36 ms |
| 4 KB | 1.99 ms | 0.47 ms | rd | 0.49 ms | 0.44 ms |
| 16 KB | 1.88 ms | 0.49 ms | rd | 0.49 ms | 0.76 ms |
| 64 KB | 1.87 ms | 1.62 ms | rd | 1.63 ms | 2.02 ms |
| 256 KB | 3.90 ms | 7.28 ms | ring | 3.88 ms | 5.50 ms |
| 1 MB | 15.7 ms | 35.7 ms | ring | 15.7 ms | 17.3 ms |
| 16 MB | 275 ms | 554 ms | ring | 271 ms | 253 ms |

- **Small all-reduces are 4.2× faster** than with ring alone (1.98 → 0.47
  ms at 1 KB), and auto picks the faster algorithm at every measured size.
- **The model's crossover is ~116 KB; the measured one lies between 64 KB
  and 256 KB.** Predictions are within ~10% at 4 KB, 1 MB and 16 MB
  and ~25% at 1 KB and 64 KB, but 55% too high at 16 KB and 42% too high at
  256 KB. Choosing an algorithm only needs them ranked correctly.
- **Calibration bug, found by this table.** The first calibration timed a
  loop of ring neighbour exchanges and reported α = 10 µs on a 113 µs link:
  once the loop is running each message has already arrived when it is
  asked for, so it times the pipeline, not the latency. Auto then switched
  to ring at 16 KB, where doubling is 4× faster. Pairwise ping-pong fixed
  it.
- **Pipelining does nothing at 1 Gbit/s, and the model says why.**
  Segment sizes from 64 KB to 16 MB (no pipelining) are within run-to-run
  noise. γ is 0.5% of β, and the trace of 4 MB ring all-reduces shows
  98.9% of the time in `sendrecv` and 1.1% in `reduce`: there is no
  computation worth overlapping. It should matter once the link is ~100×
  faster than memory-bound addition, which M3b tests at 10 Gbit/s.
- The 16 MB case still varies between runs (271–331 ms for identical
  settings); M3b investigates.

## ringlink vs Gloo (M3b)

```bash
scripts/cluster.sh 8 1gbit 100us -- build/ringlink_collective allreduce 16777216
scripts/cluster.sh 8 1gbit 100us -- python3 bench/gloo_allreduce.py 16777216
```

runs ringlink (auto) and then PyTorch 2.5.1's Gloo backend back to back in
the same containers with the same shaping, sizes and timing: barrier before
every iteration, each iteration timed at its slowest rank, median of up to
200. Gloo runs at its defaults; nothing is tuned down.

**8 ranks, 1 Gbit/s, 100 µs** (two back-to-back repetitions agreed within 5%):

| Size | Gloo | ringlink | ringlink speedup |
| --- | --- | --- | --- |
| 1 KB | 3.64 ms | 0.47 ms | **7.6×** |
| 16 KB | 3.67 ms | 0.49 ms | **7.7×** |
| 64 KB | 3.75 ms | 1.63 ms | 2.3× |
| 256 KB | 4.04 ms | 3.88 ms | 1.04× |
| 1 MB | 17.9 ms | 15.7 ms | 1.1–1.2× |
| 4 MB | 67.0 ms | 66.6 ms | 1.0× |
| 16 MB | 325 ms | 271 ms | 1.1× |

**8 ranks, 10 Gbit/s, 100 µs:**

| Size | Gloo | ringlink | ringlink speedup |
| --- | --- | --- | --- |
| 1 KB | 3.59 ms | 0.48 ms | **7.5×** |
| 64 KB | 3.76 ms | 0.81 ms | **4.7×** |
| 256 KB | 3.75 ms | 2.30 ms | 1.6× |
| 1 MB | 7.79 ms | 6.11 ms | 1.3× |
| 4 MB | 32.2 ms | 24.2 ms | 1.3× |
| 16 MB | 121 ms | 104 ms | 1.16× |
| 64 MB | 459 ms | 443 ms | 1.04× |

Where the wins come from:

- **Small messages: algorithm choice.** Gloo's PyTorch backend runs a ring
  for every size; at 1 KB on 8 ranks that is ~3.6 ms of pure latency.
  ringlink's cost model switches to recursive doubling (3 steps instead of
  14). This is the headline: **7.5× lower latency for small all-reduces.**
- **Large messages: a tie, as it should be.** Both libraries run a ring and
  hit the same ceiling. With one core per rank ringlink is 4–30% ahead at 1–16
  MB; with two cores per rank (below) they are equal. Nobody beats the
  ceiling without sending fewer bytes.

### What limits large messages at "10 Gbit/s"

The shaped link is not the limit; the host is. Point-to-point ping-pong
between two containers tops out at **0.577 GB/s** (4.6 Gbit/s). In a ring
every rank sends and receives at once on one core, which halves that to
~0.29 GB/s, and both libraries measure busbw 0.24–0.30 GB/s. The evidence:

| Measurement | Result |
| --- | --- |
| Time split in 16 MB ring all-reduces (trace) | 98.5% `sendrecv`, 1.5% `reduce` |
| CPU time, whole benchmark run | user 0.2 s, **sys 5.7 s (96% kernel)** |
| Syscall time, local 4-rank run (`strace -c`) | 67% `sendmsg`, 32% `recvfrom`, `epoll_wait` 48 calls total |
| 2 cores per rank instead of 1 (16 MB) | ringlink 105 → 91 ms; Gloo 121 → 91 ms: equal |

The cost is the kernel copying bytes through TCP, not ringlink's code, the
reduction, or the event loop. Gloo gains more from a second core because it
runs two worker threads by default.

### Optimization log

Every attempt, including the ones that did not help.

| # | Change | Evidence | Result |
| --- | --- | --- | --- |
| 1 | Recursive doubling + cost-model selection (M3) | 8 ranks, 1 KB | 1.98 → 0.47 ms (4.2×) |
| 2 | Calibrate α by pairwise ping-pong, not a ring-exchange loop | α measured 10 µs on a 113 µs link | Auto now picks the faster algorithm at every size; 16 KB 1.88 → 0.49 ms |
| 3 | Pipelining segment size, 1 Gbit/s | 64 KB … 16 MB segments | No effect (within noise): reduction is 1.1% of time |
| 4 | Pipelining segment size, 10 Gbit/s | 16 MB on 8 ranks: 64 KB 123 ms, **256 KB 105 ms**, 1 MB 113 ms | Kept 256 KB: small segments cost syscalls, large ones lose overlap |
| 5 | Vectorize the reduction | `-fopt-info-vec`: already vectorized (SSE) at -O3; reduction is 1.5% of time | Not pursued (AVX would save <1%) |
| 6 | Replace epoll with io_uring / busy polling | 48 `epoll_wait` calls in a whole run; syscall time is in `sendmsg`/`recvfrom` | Not pursued: nothing to gain |
| 7 | `MSG_ZEROCOPY` sends | Between containers the kernel delivers locally and copies anyway | Not pursued here; worth measuring on real NICs (M7) |
| 8 | More CPU per rank | 2 cores: 16 MB 105 → 91 ms | Confirms kernel-bound. Next step: a second connection + thread per peer, which is what lets Gloo use the extra core |

## PyTorch backend (M4)

```python
import ringlink                       # registers the "ringlink" backend
torch.distributed.init_process_group("ringlink")
model = DistributedDataParallel(model)  # unchanged DDP script
```

```bash
pip install --no-build-isolation .    # builds against the installed torch (pinned: 2.5.1, CPU)
```

`python/backend.cpp` subclasses PyTorch's `c10d::Backend` and implements
what DDP calls on CPU: `allreduce` (each gradient bucket, every step),
`broadcast` (parameters at start-up, BatchNorm buffers before each
forward), `allgather` (shape checks at start-up)
and `barrier`. Scope is DDP; FSDP would also need reduce-scatter.

**Asynchronous by design.** DDP's reducer launches an all-reduce as soon as
a bucket's gradients are ready and calls `getFuture()` on the result,
which PyTorch's base `Work` class does not implement. So every call queues
a task to one progress thread that owns the Communicator and returns a
`Work` backed by a `c10::ivalue::Future` at once. While bucket k is on the
wire, backward keeps computing the gradients of bucket k+1. The single
thread also runs collectives strictly in call order, and every rank issues
the same order, so ranks never disagree about which collective is next.
`RINGLINK_SYNC=1` runs collectives in the calling thread instead, as the
baseline for M5.

**Rendezvous through PyTorch's store.** torchrun's TCPStore already owns
`MASTER_PORT`, so rank 0 picks a free port and a random job ID and
publishes both through the store that PyTorch hands every backend.

**Tested** by `tests/test_torch_backend.py` on 3 processes: every dtype and
op, non-contiguous tensors, all-gather, async futures with
`.then()`, rejection of unsupported dtypes, and DDP training (several
buckets in flight, BatchNorm buffers) on ringlink vs Gloo: replicas stay
bitwise identical, and final weights match Gloo's to 1.5e-8 (summation
order).

### M4 results: CIFAR-10 on the emulated cluster

A 2.2M-parameter CNN (9 MB of gradients per step), global batch 256 split
across ranks, one core per rank, 1 Gbit/s links with 100 µs delay. Same
script for both backends; only the backend name differs.

**Throughput** (40 steps, first 5 excluded):

| Ranks | ringlink | Gloo | ringlink scaling efficiency |
| --- | --- | --- | --- |
| 1 | 285 img/s | 276 img/s | – |
| 4 | 686 img/s | 670 img/s | 60% |
| 8 | 869 img/s | 870 img/s | 38% |

- **Throughput matches Gloo** (within 2.5%). DDP's buckets are megabytes,
  where M3b showed both libraries at the same ceiling; ringlink's
  small-message advantage does not come into play.
- **Scaling is communication-bound.** Each step moves 9 MB of gradients
  through a ring on 1 Gbit/s links: about 135 ms, against a compute time
  that shrinks from 900 ms on one rank to ~110 ms on eight. M5 measures how
  much of that communication the async progress thread already hides.

**Accuracy** (3 epochs, same global batch and hyperparameters, test set of 10,000):

| Setup | Test accuracy | Throughput |
| --- | --- | --- |
| 1 rank | 71.6% | 257 img/s |
| 4 ranks, ringlink | 69.2% | 668 img/s |
| 4 ranks, Gloo | 69.8% | 679 img/s |

- **ringlink trains like Gloo:** 0.6 points apart, which is within the
  run-to-run spread of one seed (the two backends sum floats in different
  orders, so trajectories diverge slightly).
- **4 ranks vs 1 rank is 2.4 points lower for both backends,** so it is not
  the communication. DDP keeps BatchNorm statistics per rank: each rank
  normalises over 64 images instead of 256. `SyncBatchNorm` would close the
  gap at the cost of an extra all-reduce per BatchNorm layer.
- One run per configuration; treat sub-point differences as noise.

## Overlapping communication with computation (M5)

DDP already groups gradients into buckets and launches each bucket's
all-reduce from an autograd hook while backward continues. Whether that
actually overlaps depends on the backend returning immediately, on bucket
sizes, and on not running user callbacks on the progress thread. M5
measures all three.

All runs: 8 ranks, 1 Gbit/s, 100 µs, CIFAR-10 CNN, 40 steps.
`RINGLINK_SYNC=1` makes collectives block in the caller (no overlap); the
`noop` hook skips communication entirely (the no-network upper bound).

### Finding 1: DDP's default bucket hides nothing for this model

| 2 cores/rank | async | blocking |
| --- | --- | --- |
| 25 MB buckets (DDP default) | 885 img/s | 883 img/s |

A trace of rank 0 (`RINGLINK_TRACE` plus timestamps around `backward()`)
showed why: the model's 9 MB of gradients fit in **one** 25 MB bucket,
which is only full 73 ms into a ~90 ms backward. The single all-reduce
starts with almost no compute left to hide behind. My first guess, that
one core cannot both compute and drive TCP, was wrong: the same flat
result held with two cores.

### Finding 2: smaller buckets let the big layer go early

| | async | blocking | async gain |
| --- | --- | --- | --- |
| 1 MB buckets, 1 core/rank | 832 img/s | 720 img/s | **+16%** (step 354 → 306 ms) |
| 1 MB buckets, 2 cores/rank | 926 img/s | 815 img/s | **+14%** (step 312 → 273 ms) |
| 0.25 MB buckets, 2 cores/rank | 905 img/s | 784 img/s | +15% |

With 1 MB buckets the 8.4 MB fully-connected layer gets a bucket of its
own. Its gradient is ready early in backward and goes on the wire while the
convolutions, most of the compute, are still running.

### Finding 3: one progress thread lost to Gloo; two streams beat it

With 1 MB buckets on 2 cores Gloo was ahead (959–989 img/s vs 926–948).
Hypothesis: DDP fires several bucket all-reduces in quick succession, and
one progress thread runs them strictly one after another, while Gloo's two
worker threads keep two on the wire and spread the kernel's TCP work over
two cores. Test: with **one** core per rank Gloo's lead disappeared (856 vs
878 img/s), as the hypothesis predicts.

Fix: `RINGLINK_STREAMS` (default 2) independent Communicators, each with
its own TCP mesh and progress thread. All-reduce k goes to stream k mod n;
every rank issues the same calls in the same order, so every rank makes
the same assignment (choosing by memory address or by timing would differ
between ranks and deadlock). An operation on a tensor that is still in
flight waits for the earlier operation, so PyTorch's in-order semantics
hold. A test issues two async all-reduces on the same tensor; with the
ordering removed it failed 5 of 5 runs.

| 8 ranks, 1 MB buckets, 2 cores/rank | runs (img/s) | median |
| --- | --- | --- |
| Gloo | 989, 902, 984 | 984 |
| ringlink, 1 stream | 948 | 948 |
| **ringlink, 2 streams** | 1044, 1032, 1062 | **1044 (+6% over Gloo)** |

Every 2-stream ringlink run beat every Gloo run. Against blocking
collectives, async plus two streams cuts step time **22%** (312 → 245 ms).
The no-communication bound is 1,678–1,758 img/s, so ~120 ms of
communication per step is still exposed: 9 MB through a 1 Gbit/s ring
takes longer than the backward pass it could hide behind.

### Finding 4: a deadlock with PowerSGD, and a mismatch both libraries hit

PyTorch's PowerSGD hook calls `.wait()` on a new all-reduce from inside a
future callback. Callbacks run on whichever thread completes the future,
which was ringlink's progress thread: it waited on work queued behind
itself, forever. Futures are now completed on a separate thread. A
regression test runs PowerSGD under DDP; it hung before the fix.

With several buckets, PowerSGD on CPU then failed on **both** backends:
callbacks for different buckets finish in different orders on different
ranks, so ranks issue collectives in different orders. Gloo reported
`Connection reset by peer`; ringlink's tag check reported the actual
problem: `rank 0 is in allreduce #25 (f32) but rank 1 sent allreduce #25
(f32): sizes differ (1920 vs 36864 bytes per step)`. With one bucket the
order is fixed and both work:

| Default buckets, 2 cores/rank | ringlink | Gloo |
| --- | --- | --- |
| No compression | 868 img/s | 892 img/s |
| PowerSGD, rank 2 | **1,366 img/s** | 1,299 img/s |

PowerSGD sends low-rank factors instead of full gradients: +57%
throughput. Its accuracy after 40 steps is lower (30% vs 41%); compression
with error feedback needs longer runs to judge.

## Failures, slow nodes and lossy links (M6)

### Failing fast, everywhere at once

A collective that cannot finish must fail with an error, not hang. Three
mechanisms:

- **Deadlines.** Every wait is bounded by `RINGLINK_TIMEOUT_MS`. Startup
  has its own, longer `RINGLINK_CONNECT_TIMEOUT_MS` (default 60 s): ranks
  start seconds apart, and one setting for both made rank 0 give up on
  slow-starting containers the first time this was tried. In the PyTorch
  backend `RINGLINK_TIMEOUT_MS` overrides the process-group timeout, which
  defaults to 30 minutes.
- **Abort.** On any failure a communicator shuts down all its sockets.
  Neighbours blocked on it see the connection close at once instead of
  each waiting out its own deadline. A test gives rank 0 a 300 ms deadline
  and rank 1 a 20 s one; rank 1 fails within milliseconds of rank 0 (and,
  with the abort removed, waits for its own timeout; that version of the
  test failed until the test kept rank 0 alive, because an exiting rank
  closes its sockets anyway and hid the difference).
- **Errors that name the problem:** the peer, the operation and sequence
  number, and the flight-recorder history.

`scripts/fault.sh MODE` runs an all-reduce loop on 8 ranks, injects a fault
into rank 3 and records when each survivor noticed (timeout 2 s):

| Fault | How it looks to the network | First survivor | All 7 survivors |
| --- | --- | --- | --- |
| `kill` (process dies) | kernel closes its sockets | ≤42 ms | **≤46 ms** |
| `pause` (process frozen) | sockets stay open, nothing arrives | 2,020 ms | 2,022 ms |
| `partition` (100% packet loss) | nothing arrives, nothing closes | 2,071 ms | 2,073 ms |

Times are measured from just before the `docker` command that injects the
fault, so they include Docker's own latency and are upper bounds. A dead
process is detected in tens of milliseconds. A frozen one or a
partition can only be detected by a deadline, since nothing on the wire
distinguishes "slow" from "gone". Once one rank notices, abort spreads it
to everyone within ~2 ms. Recovery is then a restart from a checkpoint
(e.g. `torchrun --max-restarts`); rebuilding the ring without the dead
rank and continuing is future work.

### One degraded rank

8 ranks, 1 Gbit/s, 100 µs; one rank (rank 3) degraded via `SLOW_RANK`:

| Condition | 64 KB median | 64 KB p99 | 16 MB median | 16 MB busbw |
| --- | --- | --- | --- | --- |
| Healthy | 1.65 ms | 2.55 ms | 322 ms | 0.091 GB/s |
| Link at 250 Mbit/s | 3.15 ms | 3.65 ms | 999 ms | 0.029 GB/s |
| CPU limited to 0.25 core | 1.68 ms | **34.9 ms** | 436 ms | 0.067 GB/s |

- **A slow link sets the pace for everyone.** Every ring step waits for its
  slowest link, so the job runs at roughly the slow link's speed (−68%).
  Reordering the ring cannot help: every order passes through the slow
  rank's link. Uneven chunk sizes cannot either: in a ring every chunk
  crosses every link. The real bound is better than ring: the slow rank
  only *needs* to send its own (p-1)/p share once, about half of what a
  ring makes it send, so a slow-rank-aware algorithm could roughly halve
  the damage. Not built; noted as the next step.
- **A slow CPU mostly hurts the tail.** Medians barely move; the 0.25-core
  quota throttles the process in bursts, and p99 jumps 14×.

### Packet loss

Loss on rank 3's link only:

| Loss | 64 KB p99 | 4 MB median | 4 MB p99 |
| --- | --- | --- | --- |
| 0% | 2.66 ms | 67 ms | 74 ms |
| 0.1% | 6.05 ms | 103 ms | 108 ms |
| 1% | 10.5 ms | 144 ms | 361 ms |
| 1%, `RTO_MIN=5ms` | 9.7 ms | 144 ms | 378 ms |

0.1% loss on one link costs 50% on large all-reduces; 1% makes p99 5×
worse. **Lowering TCP's minimum retransmission timeout from 200 ms to
5 ms changed nothing**, which disproved the hypothesis going in: on a
sub-millisecond link most losses are repaired by fast retransmit, not
timeouts. The cost is congestion control (CUBIC) treating random loss
as congestion and shrinking the window. The next experiment is BBR, which
does not back off on random loss; the host has the module but loading it
needs root (`sudo modprobe tcp_bbr`).

## Compression and LoRA (M8)

Two ways to send fewer bytes: compress what is sent, or train fewer
parameters.

### bf16 on the wire

`RINGLINK_COMPRESS=bf16` sends f32 all-reduce data as bfloat16 (the top 16
bits of a float: same range, ~3 significant digits) and adds in f32. It
lives inside the ring, so it works for any model with no hook:

- **Reduce-scatter** sends each partial sum rounded to bf16 and adds what
  arrives in f32.
- **Before the all-gather the owner of each finished chunk rounds its own
  copy to bf16.** Every rank then holds exactly the values that travelled,
  so ranks still agree to the bit. Without that step the owner keeps the
  unrounded f32 and replicas drift; the bitwise test fails (checked by
  removing it).
- Error is bounded by p roundings of 2⁻⁸ each on partial sums (tested on
  100k random floats at p = 3, 5, 8). Integer data is never compressed.
  Ranks configured differently fail fast with "sizes differ".
- The cost model knows the ring moves half the bytes, so the
  ring/doubling crossover moves accordingly. Doubling (small messages)
  is not compressed: it is latency-bound.

Raw all-reduce, 8 ranks, 1 Gbit/s:

| Size | f32 | bf16 | speedup |
| --- | --- | --- | --- |
| 256 KB | 3.88 ms | 2.00 ms | 1.9× |
| 1 MB | 15.7 ms | 7.80 ms | 2.0× |
| 4 MB | 66.4 ms | 32.8 ms | 2.0× |
| 16 MB | 263 ms | 138 ms | 1.9× |

**Training, CIFAR-10 CNN, 8 ranks, 2 cores, 1 MB buckets** (three
interleaved runs for the deciding pair):

| Setup | img/s |
| --- | --- |
| Gloo | 1,033 |
| ringlink | 1,083 |
| Gloo + PyTorch's `fp16_compress_hook` | 1,217, 1,193, 1,189 (median 1,193) |
| **ringlink + bf16** | **1,392, 1,407, 1,357 (median 1,392)** |

ringlink's built-in compression trains **17% faster than Gloo with
PyTorch's compression hook**, and every run beat every Gloo run. The hook
casts whole buckets in Python-visible tensors before and after a plain
all-reduce; ringlink converts each 256 KB segment inside the ring as it
goes out. **Accuracy is unaffected:** 3 epochs on 4 ranks reached 71.1%
with bf16, against 69.2% (ringlink f32) and 69.8% (Gloo), all single runs.

### LoRA vs full training

LoRA (Hu et al., 2021) freezes the model and trains a low-rank update
B·A next to chosen weight matrices; only A and B have gradients, so DDP
all-reduces r·(in+out) numbers per layer instead of in·out. The training
script implements it in ~20 lines (`LoRALinear`) on a small vision
transformer (2.7M parameters; rank-8 adapters on every attention block's
qkv and output projections, plus the classifier).

ViT on CIFAR-10, 8 ranks, 2 cores, 30 steps:

| | Gradients per step | Gloo | ringlink |
| --- | --- | --- | --- |
| Full training | 10.8 MB | 355 img/s | 349 img/s |
| Full, compressed (Gloo fp16 hook / ringlink bf16, 1 MB buckets) | 10.8 MB | 422 img/s | 431 img/s |
| **LoRA, rank 8** | **0.23 MB (47× less)** | 498 img/s | 500 img/s |

- **LoRA trains 41% faster than full training, and the backends tie.**
  With 47× less to send, communication stops mattering for this model, and
  so does the choice of library. Part of the 41% is compute: frozen layers
  skip their weight gradients.
- **Compression helps the ViT less than the CNN** (+21% over full
  training, ~2% over Gloo's hook, within noise): its attention layers make
  it compute-heavy, so communication is a smaller share of a step.
- The ViT here is trained from scratch, so its accuracy after 30 steps
  says nothing about LoRA; these runs measure throughput only. QLoRA
  (4-bit base weights) needs a GPU library and is out of scope.

## Ordering collectives issued from callbacks (M9)

M5 found that PowerSGD with several DDP buckets fails on CPU backends:
ranks issue collectives from completion callbacks in different orders, and
ringlink's tag check reported `rank 0 is in allreduce #25 but rank 1 sent
allreduce #25: sizes differ`.

**Why it works on NCCL and not on CPU backends.** ProcessGroupNCCL marks a
collective's future complete as soon as the work is queued on the GPU
stream, so `.then()` callbacks run immediately, in issue order, on every
rank. A CPU backend completes the future when the data has actually
arrived, which happens at a different moment on each rank, so callbacks
(and the collectives they issue) run in a different order on each rank.

**The fix: name collectives the same way on every rank, then agree on an
order.** With `RINGLINK_ORDER=negotiate`:

- Every collective gets a **logical id**. Collectives the program issues are
  numbered in program order (`#12`); one issued from inside a callback is
  named after the collective whose completion ran that callback (`#12.1`,
  "first child of #12"). The backend knows which completion is running
  because it runs the callbacks itself, on its completion threads. The id
  is the same on every rank, however late the callback runs.
- One executor thread repeatedly **all-gathers the ids each rank has ready**
  (over a second, control-only mesh) and runs the smallest id that every
  rank has. All ranks therefore run the same collectives in the same order.
  This is Horovod's negotiation, keyed by logical id instead of tensor name.

A test forces the problem: two callbacks issue all-reduces, one deliberately
late on rank 0 and the other on the remaining ranks. Without ordering it
fails every time with the size-mismatch error; with ordering it passes.
A DDP + PowerSGD test with one bucket per layer fails 5 of 5 runs without
ordering and passes with it, with replicas bit-identical.

**Results** (CIFAR-10 CNN, PowerSGD rank 2, 1 MB buckets, 8 ranks, 2 cores
each, 20 steps; a run counts as failed if any rank errors or hangs):

| Backend | Runs that completed |
| --- | --- |
| Gloo | **0 of 10** |
| ringlink, default ordering | 1 of 10 |
| ringlink, `RINGLINK_ORDER=negotiate` | **15 of 16** |

Throughput of the completed negotiated runs: median 1,406 img/s, the same
as unordered ringlink's one completed run (1,402) and above any
configuration in M5, so negotiation is not the bottleneck here. The one
negotiated failure did not recur in 6 further runs with full logging, so
its cause is not established; the race described below is the likeliest
candidate.

**Cost and limits.** Each collective costs one extra small all-gather (the
id lists, 512 bytes per rank), and collectives run one at a time rather than
on two streams, so this mode is for hooks that need it, not the default.
One race remains: if a collective finishes before the program attaches its
`.then()`, PyTorch runs the callback immediately on the caller's thread,
and its collectives are numbered as program-order ones. PowerSGD attaches
its callbacks right after issuing, so the window is microseconds; ringlink
cannot close it without changes in PyTorch.

**Deterministic mode.** `RINGLINK_DETERMINISTIC=1` skips calibration and
uses a fixed cost model, so the algorithm chosen for a size (and therefore
the floating-point summation order) is the same on every run, not only on
every rank. A message near the ring/doubling crossover could otherwise
switch algorithm between runs depending on a startup measurement.

## Surviving failures without restarting (M10)

Until now a failure ended the job: every rank aborted and the job restarted
from a checkpoint. M10 lets the survivors carry on and lets a restarted node
back in.

**Why not inside DDP.** A PyTorch process group has a fixed size for its
whole life. So M10 exposes ringlink's communicator to Python directly
(`ringlink._C.Communicator`) and builds elastic training on top of it,
outside `torch.distributed`. The training method that suits this best is
**DiLoCo** (Douillard et al., 2023): each worker takes H local optimizer
steps, then all workers average their *pseudo-gradient* (global weights
minus local weights) with one all-reduce and apply it with an outer
optimizer. One all-reduce every H steps is easy to make survive a failure,
and it suits slow networks. **FedAvg** is the same loop with outer learning
rate 1 and no momentum, so one script (`bench/diloco.py`) runs both.

**How membership works.**

```
 ┌──────────────┐  join / waiting?   ┌──────────────┐
 │ coordinator  │◄───────────────────│ worker ×N    │  ringlink.Elastic
 │ (one process)│───────────────────►│              │  ringlink._C.Communicator
 └──────────────┘  rank, world,      └──────────────┘
                   rank 0's address, epoch
```

- A small **coordinator** process (`python -m ringlink.coordinator`, the role
  torchft calls a "lighthouse") knows the current group. Workers never
  decide among themselves who is alive.
- When a collective fails (a peer died: detected in milliseconds by abort
  propagation, or at the deadline if it froze), each survivor drops its
  ring and asks to join a new group. The coordinator closes the round when
  every current member is back, or `--quorum-wait` seconds after the first
  one asked (someone is missing), assigns new ranks, rank 0's address and a
  new **epoch**, which becomes the ring's job id so old and new rings can
  never connect.
- Survivors rebuild the ring and raise `Reconfigured`; the training loop
  drops the interrupted outer step. The survivors already hold identical
  state, so nothing is copied.
- A restarted process is a **newcomer**: it asks to join and waits. At the
  group's next outer step, rank 0 asks the coordinator whether anyone is
  waiting, tells everyone with a 1-element all-reduce, and the group
  re-forms with the newcomer, who receives the global weights, outer
  momentum and step counter by broadcast from a rank that was already there.

**A split-brain bug, found on the cluster.** The first version ran the
quorum timer from the moment *anyone* asked to join. A newcomer started it
early; when the current members began rejoining at a sync point, the
expired timer closed the round after only some had arrived, and the rest
then formed a **second, independent group**: 8 workers split 5 + 3 and
trained two different models (two different final checksums). Fix: only
the current group can form the next one. The timer starts with the first
*current member's* join, and newcomers or stragglers from older groups
never start a group of their own. A test replays the exact sequence.

**Three more bugs the experiments found**, each now covered by a test that
failed before its fix:

- **Calibration deadlock.** Calibrating the cost model is itself a
  collective, so ranks must all calibrate or all skip it. Reusing the
  survivors' model while a newcomer calibrated deadlocked them, and a
  placeholder model made the newcomer pick a different algorithm for its
  first all-reduce (the tag check caught it). Now members report their model
  when they join and the coordinator hands the whole group one model, before
  any collective runs. Rebuilding a ring dropped from 3.3 s to 0.14 s.
- **Survivors that diverged.** A collective can complete on some ranks and
  fail on others: a ring rank is done once it has every chunk. At the last
  step of one run, two ranks finished, counted the step and exited, while
  the rest saw the failure, discarded it and redid it: same step count,
  different weights (2 of 8 checksums differed). Now each reconfiguration
  compares a hash of every rank's state (one 4-element all-reduce of
  min/max) and re-broadcasts from one rank if any differ; and ranks leave
  only after a final empty collective succeeds, which changes no state, so
  it is harmless if it completes on some ranks only.

**Results.** 8 workers, CIFAR-10 CNN, emulated WAN (100 Mbit/s, 20 ms
latency), one core each.

Communicating less often (no failures):

| Training | Local steps per worker | Wall time | Test accuracy |
| --- | --- | --- | --- |
| Synchronous (average every step) | 300 | 664 s | 46.7% |
| DiLoCo, H = 20 | 300 | 82 s | 36.6% |
| DiLoCo, H = 20, bf16 on the wire | 300 | 72 s | 37.7% |
| DiLoCo, H = 20 | 800 | 220 s | 53.5% |

For the same samples DiLoCo is **8× faster** but less accurate; for a third
of the wall time it reaches a **higher** accuracy (53.5% vs 46.7%). With 300
synchronous all-reduces of 9 MB, the slow network is the whole cost.

Failures (DiLoCo, 40 outer steps, one random worker killed every 45 s and
restarted 15 s later):

| Recovery | Wall time | Failures | Time lost per failure | Accuracy | Final weights |
| --- | --- | --- | --- | --- | --- |
| None needed (no failures) | 245 s | 0 | – | 53.5% | 8 identical |
| **Shrink, carry on, rejoin** | **297 s** | 6 | **8.7 s** | 53.6% | identical on all 7 that finished* |
| Restart everyone from the last checkpoint | 402 s | 8 | 19.6 s | 54.0% | 8 identical |

\* The last victim was still restarting when training ended.

Each reconfiguration, broken down: **shrink ≈ 2.8 s** (2 s of it is the
coordinator's quorum wait for stragglers, 0.14 s rebuilding the ring, 0.65 s
hashing and comparing state); **rejoin ≈ 2.4 s** (2.2 s broadcasting 18 MB
of weights and momentum to the newcomer). The rest of the time lost per
failure is the discarded outer step (~5.5 s of compute). Restarting pays
process start-up, rendezvous and calibration for every worker on every
failure, and the checkpoint save each step.

**FedAvg** (same script, outer learning rate 1, two classes per client, 40
rounds) completed with client dropout every 45 s, all members ending with
identical weights. Its accuracy is low with or without dropout (21.5% / 14.8%):
with H = 20 local steps on two classes each, clients drift towards their own
classes, the known non-IID problem in federated learning. The point here is
that aggregation survives dropout, not the model.

Run it: `OUTER=diloco H=20 OUTER_STEPS=40 KILL_EVERY=45 scripts/elastic.sh 8
100mbit 20ms kill -- python3 bench/diloco.py` (`none`, `kill` or `restart`);
tests: `python tests/test_elastic.py`.

## int8 compression with error feedback (M11)

`RINGLINK_COMPRESS=int8` sends a quarter of the bytes of f32: each value as
one signed byte, with one float scale per block of 256 values (scale =
block max / 127).

**Quantize once, at the owner.** bf16 (M8) rounds each partial sum at every
ring hop, which is fine with 8 mantissa bits but not with int8: the error
would compound over p-1 hops (EQuARX and ZeRO++ report the same). So the
int8 path uses a different layout, the one 1-bit Adam and ZeRO++ use:

1. Every rank sends each chunk straight to the rank that owns it, as int8
   (p-1 rounds of pairwise exchange over the full mesh).
2. The owner adds the p contributions in f32, in rank order, its own
   exactly, and quantizes the sum **once**.
3. The owner overwrites its own copy with the dequantized sum, so it holds
   exactly what the others receive, and a ring all-gather of the int8 chunks
   gives every rank the same bits.

Each rank still sends about 2(p-1)/p of the buffer, now at one byte a value.

**Error feedback** (Karimireddy et al., 2019). Rounding to 255 levels per
block drops information; small gradients next to a large one round to zero
every time and are lost. With error feedback each rank keeps what its
rounding dropped, per chunk it sends and for the sum it owns, and adds it
back before rounding the next call on the same buffer, so nothing is lost,
only delayed. Residuals are keyed by buffer address and size: DDP's bucket
buffers live for the whole run. `RINGLINK_EF=0` turns it off for
comparison.

Tests: quantization error at most half a step; ranks bit-identical at
p = 3, 5, 8 (and not, when the owner keeps its unrounded sum); a value that
always rounds to zero is recovered on average with error feedback (mean
error < 0.02) and lost without it (error 0.9); only f32 sums are
compressed.

**Raw all-reduce** (8 ranks, 1 Gbit/s, ring, median):

| Size | f32 | bf16 | int8 | int8 vs f32 | int8 vs bf16 |
| --- | --- | --- | --- | --- | --- |
| 256 KB | 3.88 ms | 1.92 ms | 2.01 ms | 1.9× | 0.95× |
| 1 MB | 15.7 ms | 7.78 ms | 5.01 ms | **3.1×** | 1.55× |
| 4 MB | 67.4 ms | 32.8 ms | 23.5 ms | **2.9×** | 1.4× |
| 16 MB | 326 ms | 145 ms | 120 ms | **2.7×** | 1.2× |

A quarter of the bytes does not give a 4× speedup: quantizing,
dequantizing and the separate exchange and gather phases cost CPU time
that a plain ring does not pay, and at 256 KB that overhead cancels the
saving against bf16.

**Training** (CIFAR-10 CNN, 8 ranks, 2 cores, 1 MB buckets, single runs):

| | img/s | vs f32 |
| --- | --- | --- |
| f32 | 1,060 | – |
| bf16 | 1,359 | +28% |
| **int8 + error feedback** | **1,440** | **+36%** |
| int8, no error feedback | 1,584 | +49% |

Accuracy after 3 epochs on 4 ranks: int8 with error feedback 69.3%,
without 70.3%, against 69.2% for f32 and 71.1% for bf16 (single runs, so
equal within noise). int8 costs no accuracy here, and this short run shows
no benefit from error feedback: this CNN's gradients quantize well. Error
feedback's value is in the cases the unit test builds (small values beside
a large one, which plain rounding zeroes every time), at a measured cost of
~9% throughput for its extra passes over the buffer. It stays on by
default because a silent bias is the worse failure.

**DiLoCo over the emulated WAN** (8 workers, 100 Mbit/s, 20 ms, 15 outer
steps): f32 82 s, bf16 72 s, int8 76 s, accuracy 36.6% / 37.7% / 36.4%.
Here int8 is no faster than bf16: with H = 20 local steps between
all-reduces, compute is most of the time and the saving is a few seconds.

## Latency-optimal collectives beyond all-reduce (M12)

M3 gave all-reduce a choice between a bandwidth-optimal ring and a
latency-optimal algorithm. Sharded training (FSDP) and mixture-of-experts
lean on the *other* collectives, often with small messages, so M12 does the
same for them, and adds all-to-all:

| Collective | Bandwidth-optimal | Latency-optimal | Steps |
| --- | --- | --- | --- |
| all-gather | ring | **Bruck**: every step doubles the blocks held | p-1 → ceil(log₂p), same bytes |
| reduce-scatter | ring | **recursive halving** (power-of-two p): swap and reduce half the remaining range with the partner across one bit | p-1 → log₂p, same bytes |
| all-to-all | **pairwise exchange**: round k sends to r+k | **Bruck**: step with distance d forwards every block whose position has bit d set | p-1 → ceil(log₂p), ~half the blocks per step |

On paper Bruck and recursive halving send the ring's bytes in fewer steps,
so they should win at every size. **Measured, they don't** (8 ranks,
1 Gbit/s, 100 µs): at 4 MB Bruck all-gather took 49 ms
against the ring's 33 ms. The model charges each step one α plus its bytes,
but a step that sends 4× more data waits on the slowest of its partners,
and per-step skew compounds. (Disabling TCP's slow-start-after-idle, the
first suspect, changed nothing.)

The measurement that mattered came from Gloo: it beat both of our
all-to-alls on small messages (0.40 vs 0.48 ms) by posting every transfer at
once. So M12 adds a third variant, **direct**: every send and receive of
the collective goes out together over the full mesh through a multi-peer
`Transport::exchange` (`sendrecv` is now its two-peer case). It pays one
round of latency (two for all-reduce: direct reduce-scatter, then direct
all-gather), sends the ring's byte count, and each chunk is still reduced
once, by its owner, in rank order, so ranks stay bit-identical.

Median time in µs, every variant forced, 8 ranks
(`RINGLINK_ALGO=ring|rd|direct scripts/cluster.sh 8 1gbit 100us --
build/ringlink_collective <op> 16777216`; Gloo: `python3
bench/gloo_allreduce.py 16777216 - <op>`):

| Collective | size | ring | rd (Bruck / halving / doubling) | **direct** | Gloo |
| --- | --- | ---: | ---: | ---: | ---: |
| all-reduce | 4 KB | 1873 | 489 | **355** | 3584 |
| all-reduce | 64 KB | 1868 | 1630 | **1131** | 3779 |
| all-reduce | 16 MB | **273 ms** | 515 ms | 302 ms | 306 ms |
| all-gather | 4 KB | 978 | 456 | **179** | 1892 |
| all-gather | 16 MB | 146 ms | 175 ms | **129 ms** | 166 ms |
| reduce-scatter | 4 KB | 977 | 447 | **179** | 3626 |
| reduce-scatter | 16 MB | **136 ms** | 167 ms | 155 ms | 334 ms |
| all-to-all | 4 KB | 919 | 472 | **179** | 408 |
| all-to-all | 16 MB | 188 ms | 314 ms | **129 ms** | 156 ms |

What the table says, and the rule `auto` now follows:

- **The single-port latency-optimal algorithms almost never won** (1 of
  32 cases, by 1%). Direct beats them at small sizes and the ring at large
  ones. They stay available as `RINGLINK_ALGO=rd`.
- **All-gather and all-to-all: always direct.** With nothing to reduce,
  p-1 concurrent flows keep the link as busy as the ring does. Direct is
  fastest everywhere except around 1 MB, where the ring is 9% faster; a
  size rule would cost more above it (all-to-all at 16 MB: ring 188 ms,
  direct 129 ms).
- **All-reduce and reduce-scatter: direct while a chunk takes under 2α to
  send, ring after.** Here direct is 10–15% slower at large sizes: the
  concurrent flows contend, and the owner can only start reducing once
  chunks arrive, while the ring overlaps reduction with the next transfer.
  The crossover (between 64 KB and 256 KB here) is the calibrated rule
  `chunk·β < 2α`; with `auto` the sweep picks direct up to 64 KB and the
  ring from 256 KB, the faster variant at every size.

Against Gloo at small sizes: all-reduce **10×**, all-gather **10×**,
reduce-scatter **20×** (Gloo's reduce-scatter takes as long as its
all-reduce), all-to-all **2.3×**. At 16 MB ringlink is faster on every
collective, from 12% (all-reduce) to 2.5× (reduce-scatter).

`RINGLINK_ALGO=ring|rd|direct` forces one variant for every collective;
`auto` (the default) follows the rule above.

The PyTorch backend gains the entry points FSDP and MoE layers call:
`all_gather_into_tensor`, `reduce_scatter_tensor` and `all_to_all_single`
(equal splits). FSDP (v1) training on ringlink gives exactly the same
weights as on Gloo in the test.

**Mixture of experts** (`bench/moe.py`: route tokens with all-to-all, run
the local expert, all-to-all back; 8 ranks, dim 64):

| tokens per rank | ringlink layer | Gloo layer | |
| ---: | ---: | ---: | --- |
| 64 | 1.02 ms | 5.18 ms | **5.1×** |
| 256 | 1.75 ms | 4.84 ms | 2.8× |
| 1024 | 7.63 ms | 9.46 ms | 1.24× |
| 4096 | 28.9 ms | 29.0 ms | tie (bandwidth-bound) |

**FSDP** (`FSDP=1 bench/train_cifar.py`, 8 ranks × 2 cores): 568 vs 542
images/s on Gloo (+5%); the gradients are big enough that both are
bandwidth-bound and the ring is chosen.

| Decision | Alternatives | Why | Evidence |
| --- | --- | --- | --- |
| Add an all-at-once (direct) variant | Only the textbook single-port algorithms | They assume one transfer at a time; a full TCP mesh can overlap all of them | Direct fastest for every collective at small sizes |
| `auto` chooses direct vs ring by a measured rule | Keep choosing by the α-β model | The model predicted Bruck/halving win everywhere; measurements disagreed | rd fastest in 1 of 32 measured cases, by 1% |
| Keep Bruck, halving, recursive doubling behind `RINGLINK_ALGO=rd` | Delete them | They are the standard baselines, and the finding needs them to be reproducible | Table above |

## Slow links (M13)

The ring is bandwidth-optimal only if every link is equally fast. Each
rank sends 2(p-1)/p of the buffer over its link, so the slowest link sets
the pace for everyone: one node on a 250 Mbit/s link in a 1 Gbit/s cluster
made a 16 MB all-reduce take 1.00 s instead of 0.27 s (Gloo: also 1.00 s).

A slow rank cannot avoid sending its own data once and receiving the
result once, but it need not do more. ringlink finds the slow ranks
itself (below), or takes them from `RINGLINK_SLOW_RANK=3` or `=2,5`:

```
 slow rank ──piece j of segment k──▶ fast rank j        (its own data, once)
 fast ranks: add the slow pieces, ring all-reduce over segment k among themselves
 fast ranks ──segment k's result──▶ slow rank           (the result, once)
```

- The fast ranks run the ordinary ring among themselves (the ring
  functions take a member list). Before reducing a segment, the rank that
  will own piece j adds every slow rank's copy of piece j into its own, in
  rank order, so every element is still summed once along one path: ranks
  agree to the bit. Any number of slow ranks works, down to one fast rank
  acting as a hub.
- A slow link carries n bytes each way instead of 1.75n, and both
  directions are busy at once: the buffer is cut into segments, and a slow
  rank uploads segment k+1 in the same `exchange` as it downloads segment
  k's result.
- Segments: at least 8 so the pipeline fills, but none smaller than
  2(q-1)·α/β bytes (q fast ranks), what the fast ring's latency is worth;
  otherwise a 256 KB all-reduce paid 8 rings' worth of latency and got 3×
  slower.
- **How results go back depends on which side is slow.** A rank whose
  uplink is slow gets each owner's finished piece, all at once. A rank
  whose downlink is slow gets each whole segment from a single fast rank
  (all of them hold it after the ring), rotating per segment: q
  simultaneous flows overflowed the slow downlink (16 MB gained only 5%,
  4 MB lost 23%). Using one sender for everyone instead made the slow
  *uplink* case worse (16 MB: 593 → 755 ms), because that sender's own
  uplink carries a whole extra segment.

**Finding slow ranks.** Calibration's ping-pong runs in pairs, so a slow
pair cannot say which side is slow. A second measurement times each link
alone: a rank sends a 1-byte frame and then 1 MB straight after to a
neighbour, which times the gap between their arrivals. Two passes, to the
right and to the left, so every rank has two outgoing and two incoming
links measured. A link is as slow as its sender's uplink or its receiver's
downlink, so a rank's uplink is the *faster* of its two sends and its
downlink the faster of its two receives: a slow neighbour spoils only one
of each. Ranks whose slower side is at least 1.5× the median are slow.

- Ranks take turns (even, odd, and the last rank of an odd world) so none
  sends and receives at once, and each receiver acknowledges before its
  sender moves on. Without the acknowledgement a slow rank 0 was blamed on
  rank 7: rank 0's 1 MB was still queued on its own link while it timed
  rank 7, and its TCP ACKs waited behind it.
- Uniform links measure within 4% of each other; a half-speed link reads
  1.98× (part of the 1 MB lands in socket buffers early), hence 1.5×.
- **Links change**, so detection re-runs every `RINGLINK_REMEASURE_EVERY`
  large all-reduces (default 200; counted by call, so every rank
  re-measures at the same one). A re-measure takes 0.1–0.25 s: about 0.2%
  of a run at the default. `RINGLINK_SLOW_RANK=none` turns detection off.

| Cluster (8 ranks unless noted, 1 Gbit/s, 100 µs) | Detected |
| --- | --- |
| uniform (10 runs) | none |
| rank 3, 6 or 7 uplink at 250 Mbit/s | 3, 6, 7 |
| 5 ranks, rank 4 or rank 0 uplink at 250 Mbit/s | 4, 0 |
| rank 0 uplink at 500 Mbit/s (2×) | 0 |
| ranks 2 and 5 uplinks at 250 Mbit/s | 2, 5 |
| rank 5 downlink at 250 Mbit/s (policed) | 5, as a downlink |
| rank 3 both directions at 250 Mbit/s | 3 |
| rank 7 uplink at 700 Mbit/s (reads 1.2×) | none |

(Slow uplinks are shaped with `tc tbf`; a slow downlink is policed, i.e.
packets above the rate are dropped, because shaping incoming traffic needs
the host's `ifb` kernel module: `SLOW_RANK=5 SLOW_DIR=in scripts/cluster.sh
...`.)

16 MB all-reduce, median, detection off → on:

| Slow link(s) | Ring | Routed around | |
| --- | ---: | ---: | --- |
| rank 3 uplink, 4× slower | 1000 ms | 592 ms | **1.69×** |
| rank 0 uplink, 2× slower | 499 ms | 340 ms | 1.47× |
| ranks 2 and 5 uplinks, 4× slower | 1001 ms | 588 ms | 1.70× |
| rank 5 downlink, 4× slower (policed) | 1891 ms | 1554 ms | 1.22× (1 MB: 1.8×) |

The single-rank bound is n·β_slow = 537 ms at 16 MB; the pipeline gets
within 10% of it. Under policing the slow downlink drops packets and TCP
backs off, which caps what any schedule can win at large sizes.
**DDP training** on CIFAR-10 with rank 3's uplink 4× slower (8 ranks × 2
cores, 8.6 MB of gradients): 425 images/s on the ring, **556 routed
around** (+31%), 403 on Gloo.

**A link that slows mid-run** (`ringlink_collective timeline`, re-measuring
every 10 calls; rank 3's uplink cut to 250 Mbit/s at 15 s, restored at
35 s):

```
t= 14.8s call  48   290 ms  slow []
t= 15.6s call  50   785 ms  slow []     ← link slowed; ring paced by it
t= 25.5s call  60   597 ms  slow [3]    ← next re-measure found it
t= 35.2s call  76   423 ms  slow [3]    ← link restored
t= 36.6s call  80   272 ms  slow []     ← next re-measure cleared it
```

**Direct or routed around?** The pairwise ping-pong's β is the slowest
pair's, so one slow link used to inflate it for everyone (17–37 ns/B
instead of 8), and small all-reduces could pick the wrong algorithm. With
slow ranks, β now comes from the links between fast ranks (8.1–8.5 ns/B
in every setup below), and the slow link's own β decides when to route
around it. Direct sends 2(p-1)/p·n bytes over the slow link; routing
around sends n but pays 2q latencies for q fast ranks, so direct wins
while (p-2)/p · n · β_slow < 2q · α. All-reduce medians, each algorithm
forced, and what auto picks:

| Slow link(s) | 64 KB direct / around | auto | 256 KB direct / around | auto |
| --- | ---: | --- | ---: | --- |
| rank 3 uplink, 2× slower | 1.64 / 1.86 ms | direct | 7.33 / 7.67 ms | around |
| rank 3 uplink, 4× slower | 3.06 / 3.14 ms | either (a tie) | 14.4 / 9.5 ms | around |
| rank 3 uplink, 8× slower | 6.41 / 4.36 ms | around | 29.6 / 17.5 ms | around |
| ranks 2 and 5 uplinks, 4× slower | 3.34 / 2.86 ms | around | 14.7 / 9.7 ms | around |
| rank 5 downlink, 4× slower (policed) | 1.56 / 2.12 ms | direct | 15.0 / 7.0 ms | around |

At 16 KB and below direct is 2.6–5× faster everywhere, and auto picks it.
(Forced runs start on cold connections; auto's own 256 KB run with the 2×
slower link takes 6.5 ms, so routing around is right there too.)

- **With detection off** β still leaves slow links out: ring and direct
  send the same bytes over them, so the uniform-cluster crossover holds
  (8× slower uplink, 64 KB: direct 6.4 ms, ring 6.8 ms).
- **The policed downlink has a tail.** At 64 KB with a 4× slower downlink
  direct's median is better but its p95 is 6.6 ms against 2.2 ms routed
  around: it outruns the policer until packets drop. Means are equal
  (3.2–5.3 ms either way). Counting direct's bytes twice for downlinks
  fixed the p95 but made the median 40% worse for no gain in the mean, so
  it was dropped.
- **Each link is timed three times and the fastest counts.** The receiver
  asks for each probe first; when it did not, it sometimes started its
  clock with data already waiting, read a link as twice too fast, and
  the fastest of three then blamed a healthy rank. On the
  policed downlink the median often held a 200 ms TCP retransmission
  timeout and read up to 7× too slow, which sent 16 KB around an 8×
  slower downlink (1.8 ms instead of 0.5 ms). That still happens when
  every probe of the link stalls (2 of 8 runs there). In 53 runs over 10
  setups no rank was wrongly flagged or missed.
- **Reduce-scatter has no slow path** (a slow rank must send its
  (p-1)/p·n bytes either way). At 64 KB with a 4× slower uplink the ring
  is 14% faster than direct, but only because of the emulator's 32 KB
  token bucket: with `BURST=8kb` direct is 7% faster, as it is at 2× and
  8× slower.

**If no link is slow**, routing around a rank costs 40% at 256 KB, 21% at
1 MB and 5–10% at 4–16 MB (the extra hop and the segment rings' latency),
which is why the 1.5× bar sits well above the 4% jitter. Small messages
use the direct algorithm and are not affected; compression, when on, takes
precedence (it cuts every link's bytes).

| Decision | Alternatives | Why | Evidence |
| --- | --- | --- | --- |
| Slow ranks send their data once to the pieces' owners | Keep them in the ring; a tree with slow ranks as leaves | They cannot move fewer bytes than their own data and the result | 1.69× at 16 MB, within 10% of n·β_slow |
| Pipeline in segments, ≥8 of them, with a latency floor | One segment; fixed segment size | One segment serialises upload, ring and download (1 MB: 51 ms vs 36 ms); tiny segments pay a ring's latency each (256 KB: 3× slower on uniform links) | Measured both |
| Time each link one-way in both directions; a rank's side is the faster of its two links | Reuse the pairwise ping-pong; one direction only | Ping-pong cannot attribute a slow pair to one side; one direction blames a slow downlink on the neighbour that sends to it | Every slow link ≥2× found, either side; no false positive in 10 uniform runs |
| Acknowledge each measurement | Fire and forget | A sender whose data is still queued delays its ACKs to the rank it measures next | Slow rank 0 was blamed on rank 7 |
| Threshold 1.5× the median | 2× | A half-speed link reads 1.98×; uniform links vary 4% | 2× missed rank 0 at 500 Mbit/s, which gains 1.47× when caught |
| Results to a slow downlink from one rotating sender, to a slow uplink from every owner | The same for both | q flows overflow a slow downlink; one sender's uplink becomes the bottleneck otherwise | Downlink: 5% → 22% gain; uplink: 755 → 593 ms |
| Re-measure by call count | By wall-clock time | Clocks differ between ranks; call counts do not, and every rank must measure at the same call | Timeline above |

## Build and test

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure

# sanitizers
cmake -S . -B build-asan -DRINGLINK_SANITIZE=address,undefined && cmake --build build-asan -j && build-asan/ringlink_tests
cmake -S . -B build-tsan -DRINGLINK_SANITIZE=thread && cmake --build build-tsan -j
setarch -R build-tsan/ringlink_tests   # TSan needs ASLR off on newer kernels
```

Tests run each rank as a thread over real localhost sockets: odd world
sizes, zero-length and 8 MB messages, simultaneous bidirectional transfers,
and the failure paths (wrong tag, wrong length, silent peer, peer exit,
wrong job). Collective tests compare every op, dtype and reduction against
a reference for world sizes 1, 2, 3, 5, 8 and counts 0, 1, p-1, p+1, 1000,
100003 (not divisible by anything convenient). A mutation check (breaking
one ring index) makes 12 of them fail.

## Emulated cluster

Localhost is memory copying, not networking: two processes on one machine
reach ~6–8 GB/s. Every benchmark therefore runs on containers with shaped
links.

```bash
scripts/cluster.sh N RATE DELAY -- COMMAND
scripts/cluster.sh 2 1gbit 100us -- build/ringlink_pingpong 4194304
```

Each container is pinned to its own core and shapes its egress with a token
bucket (rate) feeding netem (delay, loss). Each node shapes its own sends,
so both directions of every link are limited.

### M1 result: the point-to-point ceiling

Two containers, 1 Gbit/s, 100 µs delay, median of up to 1000 round trips:

| Size | One-way time | Throughput |
| --- | --- | --- |
| 1 B | 116.6 µs | – |
| 16 KB | 123.2 µs | 0.13 GB/s |
| 1 MB | 8.64 ms | 0.121 GB/s |
| 4 MB | 35.1 ms | 0.120 GB/s |

Fitted alpha-beta model: **α = 117 µs** per message, **1/β = 0.120 GB/s**,
96% of the 1 Gbit/s (0.125 GB/s) link. Every collective result from M2 on is
reported against these numbers.

### M2 result: ring all-reduce

`scripts/cluster.sh N 1gbit 100us -- build/ringlink_collective allreduce`.
busbw is nccl-tests bus bandwidth (algbw × 2(p-1)/p), directly comparable
to the 0.120 GB/s point-to-point ceiling from M1. Median of up to 200 runs;
each run timed at its slowest rank.

| Size | 4 ranks: time | busbw | % of link | 8 ranks: time | busbw | % of link |
| --- | --- | --- | --- | --- | --- | --- |
| 1 KB | 0.86 ms | – | – | 1.94 ms | – | – |
| 256 KB | 3.28 ms | 0.120 GB/s | 100% | 3.89 ms | 0.118 GB/s | 98% |
| 1 MB | 13.7 ms | 0.115 GB/s | 95% | 15.7 ms | 0.117 GB/s | 97% |
| 4 MB | 59.8 ms | 0.105 GB/s | 88% | 67.0 ms | 0.110 GB/s | 91% |
| 16 MB | 241 ms | 0.104 GB/s | 87% | 347 ms | 0.085 GB/s | 70% |
| 64 MB | 907 ms | 0.111 GB/s | 93% | | | |

What the numbers say:

- **Bandwidth is near the limit** from 256 KB up: the ring moves the
  minimum data and keeps every link busy.
- **Small messages are pure latency.** 1 KB takes 0.86 ms on 4 ranks and
  1.94 ms on 8: 6 and 14 sequential steps of ~130 µs each, exactly
  2(p-1)·α. Doubling the ranks doubles the time. This is what M3's
  recursive doubling (log₂p steps) attacks.
- **Open question:** at 16 MB on 8 ranks busbw drops to 70% with a wide
  spread (p5 0.104, p95 0.069 GB/s). Candidates: host CPU contention with 8
  containers, or reducing a 2 MB chunk out of cache while the link idles
  (no pipelining yet). M3 and M3b measure rather than guess.
