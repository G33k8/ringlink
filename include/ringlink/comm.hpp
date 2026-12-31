// Collective operations over a Transport.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ringlink/transport.hpp"

namespace ringlink {

enum class DataType : uint8_t { f32 = 1, f64 = 2, i32 = 3, i64 = 4 };
enum class ReduceOp : uint8_t { sum = 1, max = 2, min = 3 };
enum class Collective : uint8_t {
  allreduce = 1, reduce_scatter = 2, allgather = 3, broadcast = 4, barrier = 5, alltoall = 6
};

size_t dtype_size(DataType dt);
const char* to_string(DataType dt);
const char* to_string(Collective c);

// dst[i] = op(dst[i], src[i]) for i < count.
void reduce_into(void* dst, const void* src, size_t count, DataType dt, ReduceOp op);

// bfloat16: the top 16 bits of an IEEE float (8-bit exponent, 7-bit
// mantissa), rounded to nearest even. Same range as f32, ~3 decimal digits.
void to_bf16(uint16_t* dst, const float* src, size_t count);
void from_bf16(float* dst, const uint16_t* src, size_t count);

// int8 with one float scale per block of kInt8Block values: scale = block
// max / 127, value = round(x / scale). Packed as [scales][int8 values].
constexpr size_t kInt8Block = 256;
size_t int8_packed_bytes(size_t count);
void quantize_int8(uint8_t* dst, const float* src, size_t count);
void dequantize_int8(float* dst, const uint8_t* src, size_t count);

// One entry of the flight recorder: what this rank was doing, and whether
// it finished. Dumped on failure so ranks' histories can be lined up.
struct Record {
  uint32_t seq;
  Collective op;
  DataType dtype;
  size_t count;
  enum State : uint8_t { running, done, failed } state;
};

// The alpha-beta-gamma cost model (Hockney; Thakur, Rabenseifner & Gropp
// 2005). Sending n bytes costs alpha + n*beta; reducing n bytes costs
// n*gamma. All in seconds.
struct CostModel {
  double alpha = 0;  // per-message latency
  double beta = 0;   // per byte on the wire (1/bandwidth)
  double gamma = 0;  // per byte of local reduction

  // Predicted all-reduce time of n bytes on p ranks.
  double ring(size_t n, int p) const;
  // The model used in deterministic mode: roughly a 1 Gbit/s Ethernet
  // cluster (100 us latency, 8 ns/byte, 0.05 ns/byte to reduce).
  static CostModel pinned() { return {100e-6, 8e-9, 5e-11}; }
  double recursive_doubling(size_t n, int p) const;
  // Whether the all-at-once variant beats the ring for a reduction whose
  // per-rank chunk is `chunk` bytes: while sending a chunk takes under two
  // latencies (fitted to the M12 sweep, see Communicator::pick).
  bool direct_wins(size_t chunk) const;
  // The same choice for an n-byte all-reduce with `slow` slow ranks, whose
  // links cost slow_beta per byte. Direct moves 2(p-1)/p n bytes over a slow
  // link; routing around it moves n, but takes 2q latencies (upload, the
  // ring's 2(q-1), delivery) for q fast ranks.
  bool direct_beats_slow_path(size_t n, int p, int slow, double slow_beta) const;
};

const char* to_string(Algorithm a);

// fwd[r], bwd[r]: how long rank r took to send a fixed message to r+1 and
// to r-1, as timed by the receiver. A link is as slow as its sender's
// uplink or its receiver's downlink, so rank r's uplink is the faster of
// its two sends and its downlink the faster of its two receives: a slow
// neighbour slows only one of each. Returns the ranks whose slower side is
// at least 1.5x the median, sorted (none below 3 ranks).
std::vector<int> find_slow_ranks(const std::vector<double>& fwd, const std::vector<double>& bwd);
// Rank r's uplink and downlink times, as find_slow_ranks estimates them.
std::pair<double, double> uplink_downlink(const std::vector<double>& fwd, const std::vector<double>& bwd, int r);
// The slowest link with no slow rank at either end; 0 if there is none.
double slowest_fast_link(const std::vector<double>& fwd, const std::vector<double>& bwd, const std::vector<int>& slow);

class Communicator {
 public:
  // `known`: a cost model measured earlier on the same network. Rebuilding
  // a group after a failure (M10) then skips calibration, which takes
  // seconds on a high-latency link.
  explicit Communicator(const Options& opts, const CostModel* known = nullptr);
  ~Communicator();

  int rank() const { return t_.rank(); }
  int world() const { return t_.world(); }
  // The ranks all-reduce routes around (set or detected), sorted.
  const std::vector<int>& slow_ranks() const { return slow_; }

  // Every rank ends with the elementwise reduction of everyone's data.
  void allreduce(void* data, size_t count, DataType dt, ReduceOp op);
  // in: count * world elements; out: this rank's `count`-element slice of
  // the reduction (slice r goes to rank r).
  void reduce_scatter(const void* in, void* out, size_t count, DataType dt, ReduceOp op);
  // in: count elements; out: count * world, rank r's data at slot r.
  void allgather(const void* in, void* out, size_t count, DataType dt);
  // Every rank ends with root's data.
  void broadcast(void* data, size_t count, DataType dt, int root);
  // in: world blocks of `count` elements, block d for rank d; out: block s
  // is what rank s sent to this rank.
  void alltoall(const void* in, void* out, size_t count, DataType dt);
  void barrier();

  // Most recent collectives, oldest first.
  std::vector<Record> history() const;

  // The algorithm allreduce would use for `bytes`, and the model behind it.
  Algorithm choose(size_t bytes, DataType dt = DataType::f32) const;
  const CostModel& model() const { return model_; }
  // Per byte on the slowest slow rank's link (0: no slow rank, or not measured).
  double slow_beta() const { return slow_beta_; }

 private:
  // Runs body() as collective #seq, recording it; on failure marks the
  // communicator broken, dumps the history and rethrows with context.
  template <typename F>
  void run(Collective op, DataType dt, size_t count, F&& body);
  static uint32_t make_tag(uint32_t seq, Collective op, DataType dt);
  std::string dump_history() const;

  // `members`: run the ring over these ranks only (bounds then has one
  // chunk per member, by position); null means every rank.
  void ring_reduce_scatter(char* buf, const std::vector<size_t>& bounds, DataType dt, ReduceOp op, uint32_t tag,
                           const std::vector<int>* members = nullptr);
  void ring_allgather(char* buf, const std::vector<size_t>& bounds, size_t esize, uint32_t tag,
                      const std::vector<int>* members = nullptr);
  // down[i]: slow_[i]'s downlink is its slow side (receive results as one
  // flow); empty means unknown (named by the user): spread them.
  void set_slow(std::vector<int> slow, std::vector<bool> down = {});
  using LinkTimes = std::pair<std::vector<double>, std::vector<double>>;
  void detect_slow(const LinkTimes& links);
  void set_slow_beta(const LinkTimes& links);
  void slow_allreduce(char* buf, size_t count, DataType dt, ReduceOp op, uint32_t tag);
  // fwd and bwd link times for find_slow_ranks, agreed across ranks.
  LinkTimes measure_links();
  // The same two ring phases with bf16 on the wire (f32 sum only).
  void ring_reduce_scatter_bf16(float* buf, const std::vector<size_t>& bounds, ReduceOp op, uint32_t tag);
  void ring_allgather_bf16(float* buf, const std::vector<size_t>& bounds, uint32_t tag);
  void allreduce_int8(float* buf, size_t count, uint32_t tag);
  void bruck_allgather(char* out, size_t count, size_t es, uint32_t tag);
  void halving_reduce_scatter(char* work, size_t count, DataType dt, ReduceOp op, uint32_t tag);
  void alltoall_bruck(const char* in, char* out, size_t count, size_t es, uint32_t tag);
  Algorithm pick(size_t chunk) const;
  void direct_allgather(char* out, size_t count, size_t es, uint32_t tag);
  void direct_reduce_scatter(char* work, const std::vector<size_t>& bounds, DataType dt, ReduceOp op, uint32_t tag);
  void direct_alltoall(const char* in, char* out, size_t block, uint32_t tag);
  void rd_allreduce(char* buf, size_t count, DataType dt, ReduceOp op, uint32_t tag);
  void calibrate();

  // Tracing: complete events for chrome://tracing / ui.perfetto.dev.
  struct Span {
    const char* name;
    int64_t start_us;
    int64_t dur_us;
  };
  int64_t now_us() const;
  void trace(const char* name, int64_t start_us);

  Transport t_;
  uint32_t seq_ = 0;
  bool broken_ = false;
  std::vector<char> scratch_;
  std::array<Record, 64> records_{};
  size_t recorded_ = 0;
  Algorithm algorithm_;
  size_t segment_bytes_;
  bool compress_bf16_;
  bool compress_int8_;
  bool error_feedback_;
  std::vector<int> slow_, fast_;  // fast_: the other ranks, the ring's members
  std::vector<bool> slow_down_;
  double slow_beta_ = 0;  // per byte on the slowest slow rank's link; 0: not measured
  bool detect_slow_;
  int remeasure_every_;
  uint64_t large_allreduces_ = 0;
  // Error-feedback residuals per buffer (keyed by address and size: DDP's
  // bucket buffers live for the whole run). send: what this rank's rounding
  // dropped from each chunk it sent; own: what rounding the sum of the
  // chunk it owns dropped.
  struct Residual {
    std::vector<float> send, own;
  };
  std::unordered_map<uint64_t, Residual> residuals_;
  std::vector<uint16_t> wire_out_, wire_in_;
  CostModel model_;
  std::string trace_path_;
  std::vector<Span> spans_;
};

}  // namespace ringlink
