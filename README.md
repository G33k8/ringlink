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
| M2 | Ring all-reduce, all-gather, reduce-scatter, broadcast, barrier | |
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
wrong job).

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
