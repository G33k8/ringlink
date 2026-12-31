// Point-to-point transport: rendezvous, a full TCP mesh, and framed
// non-blocking messaging driven by poll.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ringlink {

// Every failure (timeout, peer closed, protocol mismatch) surfaces as this.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A frame arrived with a different tag or length than the receiver
// expected: the two ranks are not running the same operation.
struct MismatchError : Error {
  MismatchError(const std::string& what, int peer, uint32_t got_tag, uint64_t got_len,
                uint32_t want_tag, uint64_t want_len)
      : Error(what), peer(peer), got_tag(got_tag), got_len(got_len), want_tag(want_tag),
        want_len(want_len) {}
  int peer;
  uint32_t got_tag;
  uint64_t got_len;
  uint32_t want_tag;
  uint64_t want_len;
};

// Which all-reduce algorithm to run. automatic picks per call from a cost
// model calibrated at startup.
// direct: every rank talks to every other at once over the full mesh (one
// or two rounds of latency, ring's byte count), instead of the single-port
// algorithms (ring, recursive doubling, Bruck) that talk to one peer at a time.
enum class Algorithm { automatic, ring, recursive_doubling, direct };

struct Options {
  int rank = 0;
  int world = 1;
  std::string master_addr = "127.0.0.1";
  uint16_t master_port = 29500;
  uint64_t job_id = 0;  // ranks from different jobs refuse to connect
  std::chrono::milliseconds timeout{30000};  // per collective / message
  // Rendezvous and mesh setup: ranks start at different times (containers,
  // schedulers), so this is longer than a sensible per-collective deadline.
  std::chrono::milliseconds connect_timeout{60000};
  Algorithm algorithm = Algorithm::automatic;
  size_t segment_bytes = 256 << 10;  // ring pipelining granularity
  // Send f32 all-reduce data as bf16 (half the bytes); sums stay f32.
  bool compress_bf16 = false;
  // Send f32 sums as int8 with a scale per 256 values, quantized once by
  // each chunk's owner (M11). error_feedback carries each rank's rounding
  // error into the next call on the same buffer.
  bool compress_int8 = false;
  bool error_feedback = true;
  // Pin the cost model instead of calibrating, so the algorithm chosen for
  // a given size is the same on every run, not just on every rank.
  bool deterministic = false;
  // Ranks behind slower links than the rest (M13). Large all-reduces then
  // keep the ring among the other ranks and move only each slow rank's own
  // data over its link, once each way. Left empty with detect_slow_ranks,
  // calibration times every link in both directions and picks the ranks
  // at least 1.5x as slow as the median, and re-measures every
  // remeasure_every large all-reduces (0: never) so a link that slows
  // down or recovers later is noticed.
  std::vector<int> slow_ranks;
  // Named ranks are slow on their downlink, not their uplink: they then
  // receive results as one flow (RINGLINK_SLOW_SIDE=down).
  bool slow_downlinks = false;
  bool detect_slow_ranks = true;
  int remeasure_every = 200;
  std::string trace_path;            // non-empty: write a Chrome/Perfetto trace

  // Reads RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT (same names as
  // torchrun) plus RINGLINK_JOB_ID, RINGLINK_TIMEOUT_MS,
  // RINGLINK_CONNECT_TIMEOUT_MS, RINGLINK_COMPRESS (bf16), RINGLINK_ALGO
  // (auto|ring|rd), RINGLINK_SEGMENT_BYTES and RINGLINK_TRACE.
  static Options from_env();
};

class Transport {
 public:
  explicit Transport(const Options& opts);
  ~Transport();
  Transport(const Transport&) = delete;
  Transport& operator=(const Transport&) = delete;

  int rank() const { return rank_; }
  int world() const { return world_; }

  void send(int peer, uint32_t tag, const void* buf, size_t len);
  void recv(int peer, uint32_t tag, void* buf, size_t len);

  // Send to `to` while receiving from `from`, progressing both at once.
  // This is the step of every ring algorithm: if each rank did a blocking
  // send and then a recv, large messages would fill the socket buffers and
  // every rank would wait on its neighbour forever. Pass -1 to skip a side.
  // The received frame must carry `rtag` and exactly `rlen` bytes.
  void sendrecv(int to, uint32_t stag, const void* sbuf, size_t slen,
                int from, uint32_t rtag, void* rbuf, size_t rlen);

  // Any number of sends and receives progressed together (one per peer
  // socket), e.g. an all-to-all that starts every transfer at once.
  struct Send {
    int peer;
    uint32_t tag;
    const void* buf;
    size_t len;
  };
  struct Recv {
    int peer;
    uint32_t tag;
    void* buf;
    size_t len;
  };
  void exchange(const Send* sends, size_t nsends, const Recv* recvs, size_t nrecvs);

  // Shuts every connection down. Peers blocked on this rank see the
  // connection close at once instead of each waiting out its own deadline,
  // so one rank's failure reaches the whole job in milliseconds.
  void abort();

 private:
  void connect_mesh(const Options& opts);

  int rank_;
  int world_;
  std::chrono::milliseconds timeout_;
  std::chrono::milliseconds connect_timeout_;
  std::vector<int> fds_;         // fds_[peer], -1 for self
};

}  // namespace ringlink
