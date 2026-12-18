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

## Status

| Milestone | What | State |
| --- | --- | --- |
| M1 | Transport: rendezvous, TCP mesh, framed non-blocking messaging, emulated cluster | done |
| M2 | Ring all-reduce, all-gather, reduce-scatter, broadcast, barrier | done |
| M3 | Pipelining, recursive doubling, cost-model algorithm selection | |
| M3b | Profile-driven optimization, head-to-head vs Gloo at 1 and 10 Gbit/s | |
| M4 | PyTorch backend, DDP training vs Gloo | |
| M5 | Async progress, communication/computation overlap | |
| M6 | Failure detection, slow and lossy links | |
| M7 | Real-cluster runs, write-up | |

## Architecture (M1)

```
 ┌──────────────── Transport ────────────────┐
 │ rendezvous  →  full TCP mesh  →  sendrecv  │
 │ (rank 0)       (handshake)      (epoll)    │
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
sleeping in `epoll_wait` only when neither can.

**Every wait has a deadline.** A silent or dead peer produces an error
naming the peer, never a hang.

### Design decisions

| Decision | Alternatives | Why |
| --- | --- | --- |
| Level-triggered epoll, interest re-armed per call | Edge-triggered | Simpler to get right: no "drain until EAGAIN" invariant. The cost (an `epoll_ctl` per call) is noise next to a network round trip. |
| Header read separately before payload | One `readv` into header + buffer | A mismatched frame never writes into the caller's buffer. |
| `sendmsg` with two iovecs | Copy header + payload into one buffer | Header and payload leave in one syscall with no extra copy. |
| `TCP_NODELAY` | Nagle on | Nagle holds small frames waiting for an ACK and adds milliseconds to small collectives. |
| Kernel socket-buffer autotuning | Fixed `SO_SNDBUF` | Setting the size disables autotuning; revisit if measurements show buffer-limited throughput. |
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
