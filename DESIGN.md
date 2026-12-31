# ringlink design

How the pieces fit, which invariants hold them together, and why each
decision went the way it did. Measurements behind the decisions are in the
README.

## Layers

```
 PyTorch DDP / torch.distributed
        │  c10d::Backend: allreduce, broadcast, allgather, barrier
 ┌──────┴───────────────────────────────────────────────┐
 │ python/backend.cpp                                    │
 │  streams (RINGLINK_STREAMS, default 2), each:         │
 │    progress thread + FIFO queue + Communicator        │
 │  in-flight table (ordering per tensor)                │
 │  completion threads (run user future callbacks)       │
 └──────┬───────────────────────────────────────────────┘
        │
 ┌──────┴───────────────────────────────────────────────┐
 │ Communicator (src/comm.cpp)                           │
 │  ring reduce-scatter / all-gather, recursive doubling │
 │  chained broadcast, barrier                           │
 │  cost model (α, β, γ) → algorithm per call            │
 │  tags (seq, op, dtype), flight recorder, abort        │
 └──────┬───────────────────────────────────────────────┘
        │ sendrecv(to, from)
 ┌──────┴───────────────────────────────────────────────┐
 │ Transport (src/transport.cpp)                         │
 │  rendezvous via rank 0, full TCP mesh, handshake      │
 │  framed messages, non-blocking sockets, poll          │
 └──────────────────────────────────────────────────────┘
```

Each layer only calls the one below it. The C++ core has no PyTorch
dependency and is tested on its own (GoogleTest, sanitizers); the backend
is a thin adapter tested through `torch.distributed`.

## Wire format

| Message | Layout |
| --- | --- |
| Hello (connect, both directions) | magic `RLNK`, protocol version, job id, rank, listening port |
| Frame | 16-byte header {tag u32, reserved u32, length u64} + payload |

The receiver always knows the tag and length it expects. A mismatching
header is an error, and the wire length is never used to size an
allocation. Integers are native-endian: the cluster is assumed homogeneous
(stated non-goal: mixed-endian clusters).

## Invariants

1. **Every rank runs the same collectives in the same order.** This is the
   contract of every collective library. ringlink checks it rather than
   trusting it: frame tags carry (sequence number, operation, dtype) and
   lengths encode counts, so a violation fails at the first exchanged
   frame with both sides named.
2. **Every rank makes the same algorithmic choices.** The algorithm for a
   call depends only on (bytes, world size, cost model, slow ranks and
   their β), all agreed across ranks by an all-reduce (max). Stream
   assignment depends only on the call count. Nothing depends on timing or
   memory addresses, which differ between ranks.
3. **Ranks agree to the bit.** Each ring chunk is summed once along one
   path, then copied; in the direct variant each chunk's owner sums what
   arrives in rank order; recursive-doubling partners compute a+b and b+a,
   which IEEE arithmetic makes identical. DDP replicas therefore never
   drift. max/min propagate NaN regardless of argument order (as torch
   does); the one exception left is max(+0, −0), where partners may keep
   differently signed zeros.
4. **A stream runs its collectives strictly in submission order**, and an
   operation touching a tensor that is still in flight on another stream
   waits for it. Together these give PyTorch's in-order semantics with two
   collectives on the wire at once.
5. **No user code runs on a progress thread.** Futures complete on separate
   threads, because PyTorch runs `.then()` callbacks on the completing
   thread and some callbacks (PowerSGD's) wait on new collectives.
6. **After any failure a communicator is dead.** Stream positions are
   unknown, so it aborts (shuts down every socket, so neighbours fail too)
   and refuses further work.

## Decisions

| Decision | Alternatives considered | Why | Evidence |
| --- | --- | --- | --- |
| `sendrecv` as the only data primitive | separate blocking send and recv | A ring step that sends then receives deadlocks once messages exceed socket buffers | Test: 8 MB both ways at once |
| `poll()` on the call's own sockets | One level-triggered epoll set for all peers (first version) | epoll reported hangups on uninvolved peers' sockets, so waits spun and skipped their deadline | Review repro: 500 ms timeout fired at 4.8 s; regression test |
| Header read before payload | One `readv` | A bad frame never touches the caller's buffer | Mismatch tests |
| `TCP_NODELAY` | Nagle | Nagle delays small frames waiting for ACKs | Small-message latency |
| Ring for large, recursive doubling for small, chosen per call by a calibrated α-β-γ model (M3) | Fixed thresholds | Adapts to the network; predictions can be checked | 4.2× at 1 KB; auto optimal at every measured size |
| All-at-once (direct) variant replaces recursive doubling / Bruck in `auto` (M12) | Keep the single-port log-step algorithms | A full TCP mesh can run every transfer of a collective at once: one or two latencies instead of log₂p | Direct fastest at small sizes for all four collectives; rd fastest in 1 of 32 cases |
| Direct vs ring for reductions: direct while chunk·β < 2α | α-β model comparison | The model ignores flow contention and lost reduction overlap; the rule is fitted to the sweep | `auto` matches the fastest variant at every measured size |
| Calibrate α by pairwise ping-pong | Ring-exchange loop | The loop pipelines and measured 10 µs on a 113 µs link | M3 calibration bug |
| 256 KB pipeline segments | 64 KB, 1 MB, none | Small: syscall cost; large: lost overlap | 10 Gbit/s sweep: 123 / 105 / 113 ms |
| Two streams, round-robin by call count | One progress thread | One thread serialised DDP buckets and lost to Gloo by 4% | 2 streams: +6% over Gloo |
| Complete futures off the progress thread | Inline | Inline deadlocked with PowerSGD | Regression test |
| Abort on first failure | Each rank waits for its own deadline | Detection spreads in ~2 ms instead of one timeout per hop | Kill: all survivors in ≤46 ms |
| Separate connect and collective timeouts | One timeout | Short collective deadlines broke container startup | Fault harness |
| Trusted network, no TLS/auth | Authenticated peers | Same model as NCCL and Gloo; messages still validated | – |

## Known limits

- **CPU and TCP only.** No GPU tensors, RDMA or shared memory. Between
  containers on one host a shared-memory path would bypass the emulated
  network and invalidate the benchmarks, so it is deliberately absent.
- **The kernel is the ceiling at high bandwidth.** At an emulated
  10 Gbit/s, 96% of CPU time is kernel TCP copying; user-space changes
  cannot fix that, only more cores, more connections or fewer bytes.
- **Slow links.** Ranks with slow uplinks or downlinks are found at
  startup and every 200 large all-reduces and routed around (1.2–1.7×
  faster). A link is caught at the next re-measure, not at once; and
  routing around a rank whose link is not slow costs 5–40%.
  At 64 KB with a 4× slower policed downlink, direct has the better
  median but the worse p95 (6.6 vs 2.2 ms); means are equal. A link that drops
  so much that every 1 MB probe hits a retransmission timeout reads too
  slow, and small messages are then routed around it needlessly.
- **Collectives issued from callbacks** (PowerSGD with several buckets)
  are ordered by logical id only in `RINGLINK_ORDER=negotiate` mode, which
  gives up stream parallelism. A callback that PyTorch runs inline (its
  future already complete when `.then()` is attached) is numbered as a
  program-order collective; ringlink cannot see that case.
- **Sync mode with comm hooks.** `RINGLINK_SYNC=1` runs collectives in the
  calling thread; a hook that issues collectives from a callback would
  then share a Communicator across threads. Use async mode with hooks.
- **Elastic membership only outside torch.distributed.** DDP's process
  group still ends on a failure; the elastic layer (`ringlink.Elastic`)
  serves training loops that call it directly, such as DiLoCo and FedAvg.
  The coordinator is a single process: if it dies, running groups carry on
  but cannot reconfigure.
- **The quorum wait is a trade-off**: shorter recovers faster but can drop a
  slow but healthy member (it rejoins at the next sync point).
