#include "ringlink/comm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace ringlink {
namespace {


template <typename T>
void reduce_typed(T* dst, const T* src, size_t n, ReduceOp op) {
  // Plain elementwise loops: the compiler vectorizes them at -O3.
  switch (op) {
    case ReduceOp::sum:
      if constexpr (std::is_integral_v<T>) {
        // Signed overflow is undefined behaviour in C++; add as unsigned so
        // integer sums wrap like they do in NCCL and PyTorch.
        using U = std::make_unsigned_t<T>;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<T>(static_cast<U>(dst[i]) + static_cast<U>(src[i]));
      } else {
        for (size_t i = 0; i < n; ++i) dst[i] += src[i];
      }
      break;
    // NaN wins, as in torch.max; std::max alone would keep or drop it
    // depending on argument order, so ranks could disagree.
    case ReduceOp::max:
      for (size_t i = 0; i < n; ++i) dst[i] = dst[i] != dst[i] ? dst[i] : src[i] != src[i] ? src[i] : std::max(dst[i], src[i]);
      break;
    case ReduceOp::min:
      for (size_t i = 0; i < n; ++i) dst[i] = dst[i] != dst[i] ? dst[i] : src[i] != src[i] ? src[i] : std::min(dst[i], src[i]);
      break;
  }
}

std::string describe(uint32_t tag) {
  auto op = static_cast<Collective>((tag >> 4) & 0xF);
  auto dt = static_cast<DataType>(tag & 0xF);
  return std::string(to_string(op)) + " #" + std::to_string(tag >> 8) + " (" + to_string(dt) + ")";
}

}  // namespace

size_t dtype_size(DataType dt) {
  switch (dt) {
    case DataType::f32: case DataType::i32: return 4;
    case DataType::f64: case DataType::i64: return 8;
  }
  throw Error("ringlink: unknown dtype");
}

const char* to_string(DataType dt) {
  switch (dt) {
    case DataType::f32: return "f32";
    case DataType::f64: return "f64";
    case DataType::i32: return "i32";
    case DataType::i64: return "i64";
  }
  return "?";
}

const char* to_string(Collective c) {
  switch (c) {
    case Collective::allreduce: return "allreduce";
    case Collective::reduce_scatter: return "reduce_scatter";
    case Collective::allgather: return "allgather";
    case Collective::broadcast: return "broadcast";
    case Collective::barrier: return "barrier";
    case Collective::alltoall: return "alltoall";
  }
  return "?";
}

void reduce_into(void* dst, const void* src, size_t count, DataType dt, ReduceOp op) {
  switch (dt) {
    case DataType::f32: reduce_typed(static_cast<float*>(dst), static_cast<const float*>(src), count, op); break;
    case DataType::f64: reduce_typed(static_cast<double*>(dst), static_cast<const double*>(src), count, op); break;
    case DataType::i32: reduce_typed(static_cast<int32_t*>(dst), static_cast<const int32_t*>(src), count, op); break;
    case DataType::i64: reduce_typed(static_cast<int64_t*>(dst), static_cast<const int64_t*>(src), count, op); break;
  }
}

const char* to_string(Algorithm a) {
  switch (a) {
    case Algorithm::automatic: return "auto";
    case Algorithm::ring: return "ring";
    case Algorithm::recursive_doubling: return "rd";
    case Algorithm::direct: return "direct";
  }
  return "?";
}

// Ring: 2(p-1) steps, each moving n/p bytes; (p-1) of them reduce n/p bytes.
// Bandwidth-optimal (2(p-1)/p * n bytes sent) but latency grows with p.
double CostModel::ring(size_t n, int p) const {
  if (p == 1) return 0;
  double f = static_cast<double>(p - 1) / p;
  return 2 * (p - 1) * alpha + 2 * f * n * beta + f * n * gamma;
}

// Recursive doubling: log2(p) steps, each exchanging and reducing all n
// bytes. Few steps, so best when alpha dominates; sends n*log2(p) bytes, so
// worst when beta does. A non-power-of-two world pays one extra fold step
// before and one copy step after (MPICH's scheme).
double CostModel::recursive_doubling(size_t n, int p) const {
  if (p == 1) return 0;
  int p2 = 1, steps = 0;
  while (p2 * 2 <= p) {
    p2 *= 2;
    ++steps;
  }
  double t = steps * (alpha + n * beta + n * gamma);
  if (p2 != p) t += 2 * (alpha + n * beta) + n * gamma;
  return t;
}

void to_bf16(uint16_t* dst, const float* src, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t u;
    std::memcpy(&u, &src[i], 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
      dst[i] = static_cast<uint16_t>((u >> 16) | 0x40);  // NaN stays NaN
    } else {
      dst[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1)) >> 16);  // round to nearest even
    }
  }
}

void from_bf16(float* dst, const uint16_t* src, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(&dst[i], &u, 4);
  }
}

size_t int8_packed_bytes(size_t count) { return (count + kInt8Block - 1) / kInt8Block * 4 + count; }

void quantize_int8(uint8_t* dst, const float* src, size_t count) {
  size_t blocks = (count + kInt8Block - 1) / kInt8Block;
  auto* q = reinterpret_cast<int8_t*>(dst + blocks * 4);
  for (size_t b = 0; b < blocks; ++b) {
    size_t lo = b * kInt8Block, hi = std::min(count, lo + kInt8Block);
    float max = 0;
    for (size_t i = lo; i < hi; ++i) max = std::max(max, std::abs(src[i]));
    float scale = max / 127.0f;
    std::memcpy(dst + b * 4, &scale, 4);
    float inv = scale > 0 ? 1.0f / scale : 0.0f;
    for (size_t i = lo; i < hi; ++i) q[i] = static_cast<int8_t>(std::nearbyint(src[i] * inv));
  }
}

void dequantize_int8(float* dst, const uint8_t* src, size_t count) {
  size_t blocks = (count + kInt8Block - 1) / kInt8Block;
  auto* q = reinterpret_cast<const int8_t*>(src + blocks * 4);
  for (size_t b = 0; b < blocks; ++b) {
    float scale;
    std::memcpy(&scale, src + b * 4, 4);
    size_t lo = b * kInt8Block, hi = std::min(count, lo + kInt8Block);
    for (size_t i = lo; i < hi; ++i) dst[i] = q[i] * scale;
  }
}

bool CostModel::direct_wins(size_t chunk) const { return chunk * beta < 2 * alpha; }

Communicator::Communicator(const Options& opts, const CostModel* known)
    : t_(opts),
      algorithm_(opts.algorithm),
      segment_bytes_(opts.segment_bytes),
      compress_bf16_(opts.compress_bf16),
      compress_int8_(opts.compress_int8),
      error_feedback_(opts.error_feedback),
      trace_path_(opts.trace_path) {
  // Calibrate even when the algorithm is forced, so benchmarks can print
  // the model's prediction next to the measurement.
  if (opts.deterministic) {
    model_ = CostModel::pinned();
  } else if (known) {
    model_ = *known;
  } else if (world() > 1) {
    try {
      calibrate();
    } catch (...) {
      t_.abort();  // peers fail now instead of waiting out their timeout
      throw;
    }
  }
}

Communicator::~Communicator() {
  if (trace_path_.empty()) return;
  std::string path = trace_path_ + ".rank" + std::to_string(rank()) + ".json";
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "{\"traceEvents\":[\n");
  for (size_t i = 0; i < spans_.size(); ++i) {
    std::fprintf(f, "%s{\"name\":\"%s\",\"ph\":\"X\",\"ts\":%lld,\"dur\":%lld,\"pid\":%d,\"tid\":0}\n",
                 i ? "," : "", spans_[i].name, static_cast<long long>(spans_[i].start_us),
                 static_cast<long long>(spans_[i].dur_us), rank());
  }
  std::fprintf(f, "]}\n");
  std::fclose(f);
}

// CLOCK_MONOTONIC is shared by every process on a host, so traces from all
// containers of the emulated cluster line up on one timeline.
int64_t Communicator::now_us() const {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void Communicator::trace(const char* name, int64_t start_us) {
  if (!trace_path_.empty()) spans_.push_back({name, start_us, now_us() - start_us});
}

// Measures alpha and beta by ping-pong between rank pairs (0,1), (2,3), ...
// and gamma with a local reduction, then takes the max across ranks so
// every rank holds the same model and therefore always picks the same
// algorithm. Uses tag 0, which no collective ever produces, and does not
// count as a collective in the flight recorder.
//
// Ping-pong, not a ring exchange: in a loop of ring exchanges the ranks
// settle into a pipeline where each message has already arrived when it is
// asked for, so the loop times the pipeline, not the latency. (The first
// version did exactly that and measured alpha = 10 us on a 117 us link.)
void Communicator::calibrate() {
  int p = world(), r = rank();
  int partner = r ^ 1;
  bool paired = partner < p;  // with odd p the last rank sits out
  auto one_way = [&](size_t bytes, int reps) {
    if (!paired) return 0.0;
    std::vector<char> buf(bytes);
    std::vector<double> ts;
    for (int i = -2; i < reps; ++i) {
      auto start = std::chrono::steady_clock::now();
      if (r < partner) {
        t_.send(partner, 0, buf.data(), bytes);
        t_.recv(partner, 0, buf.data(), bytes);
      } else {
        t_.recv(partner, 0, buf.data(), bytes);
        t_.send(partner, 0, buf.data(), bytes);
      }
      if (i >= 0) ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 2);
    }
    std::nth_element(ts.begin(), ts.begin() + ts.size() / 2, ts.end());
    return ts[ts.size() / 2];
  };
  const size_t big = 1 << 20;
  double alpha = one_way(8, 20);
  double beta = paired ? std::max(1e-13, (one_way(big, 4) - alpha) / big) : 0.0;

  std::vector<float> a(big / 4, 1.f), b(big / 4, 2.f);
  std::vector<double> ts;
  for (int i = 0; i < 5; ++i) {
    auto start = std::chrono::steady_clock::now();
    reduce_into(a.data(), b.data(), a.size(), DataType::f32, ReduceOp::sum);
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  std::sort(ts.begin(), ts.end());
  double gamma = ts[2] / big;

  double params[3] = {alpha, beta, gamma};
  std::vector<size_t> bounds(p + 1);
  for (int i = 0; i <= p; ++i) bounds[i] = 3 * i / p;
  ring_reduce_scatter(reinterpret_cast<char*>(params), bounds, DataType::f64, ReduceOp::max, 0);
  ring_allgather(reinterpret_cast<char*>(params), bounds, 8, 0);
  model_ = {params[0], params[1], params[2]};
}

// RINGLINK_ALGO applies to every collective: ring forces the bandwidth-
// optimal variant, rd the single-port latency-optimal one (Bruck, recursive
// halving/doubling), direct the all-at-once variant. Auto picks between
// direct and ring only: in the M12 sweep (README, M12: 8 ranks,
// 1 Gbit/s) rd was fastest in 1 of 32 cases, by 1%. Direct posts every transfer at once,
// so it pays one or two rounds of latency instead of p-1; its p-1
// concurrent flows also contend for the link, which costs about 10-15% at
// large sizes when the owner must then reduce what arrived.
//
// For collectives without a reduction (all-gather, all-to-all) direct was
// fastest at every size measured, so auto always uses it.
// ponytail: measured at p=8 only; a large world may want ring for large blocks.
Algorithm Communicator::pick(size_t chunk) const {
  if (algorithm_ != Algorithm::automatic) return algorithm_;
  return model_.direct_wins(chunk) ? Algorithm::direct : Algorithm::ring;
}

Algorithm Communicator::choose(size_t bytes, DataType) const { return pick(bytes / world()); }

// Every frame of a collective carries (sequence number, operation, dtype),
// and the receiver checks it. Two ranks that disagree on what they are
// doing (the usual cause of hung collectives) fail fast with a message
// naming both operations, instead of silently mixing buffers or hanging.
uint32_t Communicator::make_tag(uint32_t seq, Collective op, DataType dt) {
  return (seq & 0xFFFFFF) << 8 | static_cast<uint32_t>(op) << 4 | static_cast<uint32_t>(dt);
}

// On any failure the communicator marks itself broken and aborts its
// transport: stream positions are unknown, so continuing could mix data
// from different collectives, and closing the sockets tells every neighbour
// at once.
template <typename F>
void Communicator::run(Collective op, DataType dt, size_t count, F&& body) {
  if (broken_) throw Error("ringlink: communicator unusable after an earlier failure");
  uint32_t seq = seq_++;
  Record& rec = records_[recorded_++ % records_.size()];
  rec = {seq, op, dt, count, Record::running};
  try {
    int64_t start = now_us();
    body(make_tag(seq, op, dt));
    trace(to_string(op), start);
    rec.state = Record::done;
  } catch (const MismatchError& e) {
    rec.state = Record::failed;
    broken_ = true;
    t_.abort();
    std::string msg = "ringlink: rank " + std::to_string(rank()) + " is in " + describe(e.want_tag) +
                      " but rank " + std::to_string(e.peer) + " sent " + describe(e.got_tag);
    if (e.got_tag == e.want_tag) {
      msg += ": sizes differ (" + std::to_string(e.got_len) + " vs " + std::to_string(e.want_len) +
             " bytes per step)";
    }
    std::fprintf(stderr, "%s\n%s", msg.c_str(), dump_history().c_str());
    throw Error(msg);
  } catch (const Error& e) {
    rec.state = Record::failed;
    broken_ = true;
    t_.abort();
    std::fprintf(stderr, "ringlink: rank %d failed in %s #%u: %s\n%s", rank(), to_string(op), seq,
                 e.what(), dump_history().c_str());
    throw;
  }
}

std::vector<Record> Communicator::history() const {
  std::vector<Record> out;
  size_t n = std::min(recorded_, records_.size());
  for (size_t i = recorded_ - n; i < recorded_; ++i) out.push_back(records_[i % records_.size()]);
  return out;
}

std::string Communicator::dump_history() const {
  static const char* states[] = {"running", "done", "FAILED"};
  std::string out = "ringlink: rank " + std::to_string(rank()) + " recent collectives:\n";
  for (const Record& r : history()) {
    char line[128];
    std::snprintf(line, sizeof line, "  #%u %s %s count=%zu %s\n", r.seq, to_string(r.op),
                  to_string(r.dtype), r.count, states[r.state]);
    out += line;
  }
  return out;
}

// Ring reduce-scatter over chunks [bounds[i], bounds[i+1]) of buf. At each of
// the world-1 steps every rank sends one chunk right and receives one from
// the left, adding it to its own copy. Afterwards rank r's chunk r holds the
// full reduction. Every link is busy every step.
void Communicator::ring_reduce_scatter(char* buf, const std::vector<size_t>& bounds, DataType dt,
                                       ReduceOp op, uint32_t tag) {
  int p = world(), r = rank();
  size_t es = dtype_size(dt);
  int right = (r + 1) % p, left = (r + p - 1) % p;
  // Pipelining: each chunk moves in segments. While this rank adds segment
  // j, the kernel keeps sending what it queued and receiving segment j+1
  // into the socket buffer, so the link is not idle during the reduction,
  // and the segment being added is still in cache.
  size_t seg = std::max<size_t>(1, segment_bytes_ / es);
  scratch_.resize(seg * es);
  auto segments = [&](size_t n) { return std::max<size_t>(1, (n + seg - 1) / seg); };
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s - 1) % p + p) % p;
    int ri = ((r - s - 2) % p + p) % p;
    size_t sn = bounds[si + 1] - bounds[si], rn = bounds[ri + 1] - bounds[ri];
    char* sp = buf + bounds[si] * es;
    char* rp = buf + bounds[ri] * es;
    // At least one (possibly empty) frame per step, so even an all-empty
    // ring still synchronises its ranks (barrier relies on this).
    size_t ns = segments(sn), nr = segments(rn);
    for (size_t j = 0; j < std::max(ns, nr); ++j) {
      bool sending = j < ns, receiving = j < nr;
      size_t slen = sending ? std::min(seg, sn - std::min(sn, j * seg)) : 0;
      size_t rlen = receiving ? std::min(seg, rn - std::min(rn, j * seg)) : 0;
      int64_t start = now_us();
      t_.sendrecv(sending ? right : -1, tag, sending ? sp + j * seg * es : nullptr, slen * es,
                  receiving ? left : -1, tag, scratch_.data(), rlen * es);
      trace("sendrecv", start);
      if (receiving) {
        start = now_us();
        reduce_into(rp + j * seg * es, scratch_.data(), rlen, dt, op);
        trace("reduce", start);
      }
    }
  }
}

// Ring all-gather: rank r starts owning chunk r; finished chunks travel
// right, landing directly in place, until every rank has all of them.
void Communicator::ring_allgather(char* buf, const std::vector<size_t>& bounds, size_t es, uint32_t tag) {
  int p = world(), r = rank();
  int right = (r + 1) % p, left = (r + p - 1) % p;
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s) % p + p) % p;
    int ri = ((r - s - 1) % p + p) % p;
    int64_t start = now_us();
    t_.sendrecv(right, tag, buf + bounds[si] * es, (bounds[si + 1] - bounds[si]) * es, left, tag,
                buf + bounds[ri] * es, (bounds[ri + 1] - bounds[ri]) * es);
    trace("sendrecv", start);
  }
}

// bf16 on the wire. Reduce-scatter sends each partial sum rounded to bf16
// and adds what arrives in f32. Before the all-gather, the owner of each
// finished chunk rounds its own copy to bf16 too: every rank then holds
// exactly the values that travelled, so ranks still agree to the bit.
// Rounding happens once per hop, so the error grows with p (tested).
void Communicator::ring_reduce_scatter_bf16(float* buf, const std::vector<size_t>& bounds, ReduceOp op,
                                            uint32_t tag) {
  int p = world(), r = rank();
  int right = (r + 1) % p, left = (r + p - 1) % p;
  size_t seg = std::max<size_t>(1, segment_bytes_ / 4);
  wire_out_.resize(seg);
  wire_in_.resize(seg);
  scratch_.resize(seg * 4);
  float* incoming = reinterpret_cast<float*>(scratch_.data());
  auto segments = [&](size_t n) { return std::max<size_t>(1, (n + seg - 1) / seg); };
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s - 1) % p + p) % p;
    int ri = ((r - s - 2) % p + p) % p;
    size_t sn = bounds[si + 1] - bounds[si], rn = bounds[ri + 1] - bounds[ri];
    size_t ns = segments(sn), nr = segments(rn);
    for (size_t j = 0; j < std::max(ns, nr); ++j) {
      bool sending = j < ns, receiving = j < nr;
      size_t slen = sending ? std::min(seg, sn - std::min(sn, j * seg)) : 0;
      size_t rlen = receiving ? std::min(seg, rn - std::min(rn, j * seg)) : 0;
      if (slen) to_bf16(wire_out_.data(), buf + bounds[si] + j * seg, slen);
      int64_t start = now_us();
      t_.sendrecv(sending ? right : -1, tag, wire_out_.data(), slen * 2, receiving ? left : -1, tag,
                  wire_in_.data(), rlen * 2);
      trace("sendrecv", start);
      if (receiving) {
        start = now_us();
        from_bf16(incoming, wire_in_.data(), rlen);
        reduce_into(buf + bounds[ri] + j * seg, incoming, rlen, DataType::f32, op);
        trace("reduce", start);
      }
    }
  }
}

void Communicator::ring_allgather_bf16(float* buf, const std::vector<size_t>& bounds, uint32_t tag) {
  int p = world(), r = rank();
  int right = (r + 1) % p, left = (r + p - 1) % p;
  size_t max_chunk = 0;
  for (int i = 0; i < p; ++i) max_chunk = std::max(max_chunk, bounds[i + 1] - bounds[i]);
  wire_out_.resize(max_chunk);
  wire_in_.resize(max_chunk);
  // Round this rank's finished chunk exactly as the others will see it.
  size_t own = bounds[r + 1] - bounds[r];
  to_bf16(wire_out_.data(), buf + bounds[r], own);
  from_bf16(buf + bounds[r], wire_out_.data(), own);
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s) % p + p) % p;
    int ri = ((r - s - 1) % p + p) % p;
    size_t sn = bounds[si + 1] - bounds[si], rn = bounds[ri + 1] - bounds[ri];
    to_bf16(wire_out_.data(), buf + bounds[si], sn);  // exact: already bf16 values
    int64_t start = now_us();
    t_.sendrecv(right, tag, wire_out_.data(), sn * 2, left, tag, wire_in_.data(), rn * 2);
    trace("sendrecv", start);
    from_bf16(buf + bounds[ri], wire_in_.data(), rn);
  }
}

// int8 all-reduce, quantized once per owner (Tang et al.'s 1-bit Adam and
// ZeRO++ use the same layout). Re-quantizing a partial sum at every ring
// hop would compound the rounding error, so instead:
//   1. every rank sends each chunk straight to the rank that owns it, as
//      int8 (p-1 rounds of pairwise exchange over the full mesh);
//   2. the owner adds the p contributions in f32, its own exactly, in rank
//      order, and quantizes the sum once;
//   3. the owner replaces its own copy with the dequantized sum (so it holds
//      exactly what the others will receive), and a ring all-gather of the
//      int8 chunks gives every rank the same bits.
// Each rank sends about 2(p-1)/p * n bytes, a quarter of an f32 ring.
// With error feedback each rank adds what its rounding dropped last time
// (per chunk sent, and for the sum it owns) before rounding again, so small
// values that round to zero still accumulate (Karimireddy et al., 2019).
void Communicator::allreduce_int8(float* buf, size_t count, uint32_t tag) {
  int p = world(), r = rank();
  std::vector<size_t> bounds(p + 1);
  for (int i = 0; i <= p; ++i) bounds[i] = count * i / p;
  auto len = [&](int c) { return bounds[c + 1] - bounds[c]; };

  Residual* res = nullptr;
  if (error_feedback_) {
    uint64_t key = reinterpret_cast<uintptr_t>(buf) ^ (static_cast<uint64_t>(count) << 48);
    res = &residuals_[key];
    if (res->send.size() != count) res->send.assign(count, 0.f), res->own.assign(len(r), 0.f);
    for (size_t i = 0; i < count; ++i) buf[i] += res->send[i];
  }

  // 1. Quantize the chunks owned by others and exchange them pairwise.
  std::vector<std::vector<uint8_t>> out(p), in(p);
  for (int c = 0; c < p; ++c) {
    if (c == r) continue;
    out[c].resize(int8_packed_bytes(len(c)));
    quantize_int8(out[c].data(), buf + bounds[c], len(c));
    if (res) {
      std::vector<float> back(len(c));
      dequantize_int8(back.data(), out[c].data(), len(c));
      for (size_t i = 0; i < len(c); ++i) res->send[bounds[c] + i] = buf[bounds[c] + i] - back[i];
    }
    in[c].resize(int8_packed_bytes(len(r)));
  }
  if (res) std::fill(res->send.begin() + bounds[r], res->send.begin() + bounds[r + 1], 0.f);
  for (int k = 1; k < p; ++k) {
    int to = (r + k) % p, from = (r - k + p) % p;
    int64_t start = now_us();
    t_.sendrecv(to, tag, out[to].data(), out[to].size(), from, tag, in[from].data(), in[from].size());
    trace("sendrecv", start);
  }

  // 2. Sum the owned chunk in rank order and quantize it once.
  std::vector<float> sum(len(r), 0.f), part(len(r));
  for (int j = 0; j < p; ++j) {
    if (j == r) {
      for (size_t i = 0; i < len(r); ++i) sum[i] += buf[bounds[r] + i];
    } else {
      dequantize_int8(part.data(), in[j].data(), len(r));
      for (size_t i = 0; i < len(r); ++i) sum[i] += part[i];
    }
  }
  if (res) for (size_t i = 0; i < len(r); ++i) sum[i] += res->own[i];
  std::vector<std::vector<uint8_t>> chunk(p);
  for (int c = 0; c < p; ++c) chunk[c].resize(int8_packed_bytes(len(c)));
  quantize_int8(chunk[r].data(), sum.data(), len(r));
  dequantize_int8(buf + bounds[r], chunk[r].data(), len(r));  // 3. owner keeps what the others get
  if (res) for (size_t i = 0; i < len(r); ++i) res->own[i] = sum[i] - buf[bounds[r] + i];

  // Ring all-gather of the packed chunks, then dequantize into place.
  int right = (r + 1) % p, left = (r + p - 1) % p;
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s) % p + p) % p, ri = ((r - s - 1) % p + p) % p;
    int64_t start = now_us();
    t_.sendrecv(right, tag, chunk[si].data(), chunk[si].size(), left, tag, chunk[ri].data(), chunk[ri].size());
    trace("sendrecv", start);
    dequantize_int8(buf + bounds[ri], chunk[ri].data(), len(ri));
  }
}

// Recursive doubling: in step k every rank swaps its whole buffer with the
// rank whose id differs in bit k and reduces, so after log2(p) steps all
// hold the total. Both partners compute op(a, b) and op(b, a), which are
// bitwise equal for sum/max/min, so ranks still agree to the bit.
//
// Non-power-of-two p (MPICH's scheme): with p2 the largest power of two
// <= p and rem = p - p2, the first 2*rem ranks pair up; each even one hands
// its data to the odd one and sits out, leaving p2 ranks for the doubling;
// the odd ones then hand the result back.
void Communicator::rd_allreduce(char* buf, size_t count, DataType dt, ReduceOp op, uint32_t tag) {
  int p = world(), r = rank();
  size_t bytes = count * dtype_size(dt);
  scratch_.resize(bytes);
  int p2 = 1;
  while (p2 * 2 <= p) p2 *= 2;
  int rem = p - p2;
  int vr;  // rank among the p2 doubling participants, -1 if sitting out
  if (r < 2 * rem) {
    if (r % 2 == 0) {
      t_.send(r + 1, tag, buf, bytes);
      vr = -1;
    } else {
      t_.recv(r - 1, tag, scratch_.data(), bytes);
      reduce_into(buf, scratch_.data(), count, dt, op);
      vr = r / 2;
    }
  } else {
    vr = r - rem;
  }
  if (vr >= 0) {
    for (int mask = 1; mask < p2; mask <<= 1) {
      int vpeer = vr ^ mask;
      int peer = vpeer < rem ? vpeer * 2 + 1 : vpeer + rem;
      int64_t start = now_us();
      t_.sendrecv(peer, tag, buf, bytes, peer, tag, scratch_.data(), bytes);
      trace("sendrecv", start);
      reduce_into(buf, scratch_.data(), count, dt, op);
    }
  }
  if (r < 2 * rem) {
    if (r % 2 == 1) t_.send(r - 1, tag, buf, bytes);
    else t_.recv(r + 1, tag, buf, bytes);
  }
}

void Communicator::allreduce(void* data, size_t count, DataType dt, ReduceOp op) {
  run(Collective::allreduce, dt, count, [&](uint32_t tag) {
    int p = world();
    if (p == 1) return;
    char* buf = static_cast<char*>(data);
    int64_t start = now_us();
    Algorithm a = choose(count * dtype_size(dt), dt);
    if (a == Algorithm::direct) {
      // Direct reduce-scatter then direct all-gather: two rounds of latency,
      // the ring's byte count. Each chunk is summed once, by its owner, so
      // ranks still agree to the bit.
      std::vector<size_t> bounds(p + 1);
      for (int i = 0; i <= p; ++i) bounds[i] = count * i / p;
      direct_reduce_scatter(buf, bounds, dt, op, tag);
      size_t es = dtype_size(dt);
      std::vector<Transport::Send> sends;
      std::vector<Transport::Recv> recvs;
      int r = rank();
      for (int j = 0; j < p; ++j) {
        if (j == r) continue;
        sends.push_back({j, tag, buf + bounds[r] * es, (bounds[r + 1] - bounds[r]) * es});
        recvs.push_back({j, tag, buf + bounds[j] * es, (bounds[j + 1] - bounds[j]) * es});
      }
      int64_t t0 = now_us();
      t_.exchange(sends.data(), sends.size(), recvs.data(), recvs.size());
      trace("exchange", t0);
      trace("direct", start);
      return;
    }
    if (a == Algorithm::recursive_doubling) {
      rd_allreduce(buf, count, dt, op, tag);
      trace("rd", start);
      return;
    }
    // Counts need not divide evenly: chunk i is [count*i/p, count*(i+1)/p).
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i / p;
    if (compress_int8_ && dt == DataType::f32 && op == ReduceOp::sum) {
      allreduce_int8(reinterpret_cast<float*>(buf), count, tag);
      trace("int8", start);
      return;
    }
    if (compress_bf16_ && dt == DataType::f32) {
      ring_reduce_scatter_bf16(reinterpret_cast<float*>(buf), bounds, op, tag);
      ring_allgather_bf16(reinterpret_cast<float*>(buf), bounds, tag);
      trace("ring_bf16", start);
      return;
    }
    ring_reduce_scatter(buf, bounds, dt, op, tag);
    ring_allgather(buf, bounds, dtype_size(dt), tag);
    trace("ring", start);
  });
}

void Communicator::reduce_scatter(const void* in, void* out, size_t count, DataType dt, ReduceOp op) {
  run(Collective::reduce_scatter, dt, count, [&](uint32_t tag) {
    int p = world();
    size_t es = dtype_size(dt);
    std::vector<char> work(count * p * es);
    if (count) std::memcpy(work.data(), in, work.size());
    bool pow2 = (p & (p - 1)) == 0;
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i;
    Algorithm a = pick(count * es);
    if (p == 1) {
    } else if (a == Algorithm::direct) {
      direct_reduce_scatter(work.data(), bounds, dt, op, tag);
    } else if (a == Algorithm::recursive_doubling && pow2) {
      halving_reduce_scatter(work.data(), count, dt, op, tag);
    } else {
      ring_reduce_scatter(work.data(), bounds, dt, op, tag);
    }
    if (count) std::memcpy(out, work.data() + count * rank() * es, count * es);
  });
}

void Communicator::allgather(const void* in, void* out, size_t count, DataType dt) {
  run(Collective::allgather, dt, count, [&](uint32_t tag) {
    int p = world();
    size_t es = dtype_size(dt);
    char* buf = static_cast<char*>(out);
    if (count) std::memmove(buf + count * rank() * es, in, count * es);
    if (p == 1) return;
    Algorithm a = algorithm_ == Algorithm::automatic ? Algorithm::direct : algorithm_;
    if (a == Algorithm::direct) {
      direct_allgather(buf, count, es, tag);
      return;
    }
    if (a == Algorithm::recursive_doubling) {
      bruck_allgather(buf, count, es, tag);
      return;
    }
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i;
    ring_allgather(buf, bounds, es, tag);
  });
}

void Communicator::alltoall(const void* in, void* out, size_t count, DataType dt) {
  run(Collective::alltoall, dt, count, [&](uint32_t tag) {
    int p = world(), r = rank();
    size_t es = dtype_size(dt), block = count * es;
    const char* src = static_cast<const char*>(in);
    char* dst = static_cast<char*>(out);
    if (block) std::memcpy(dst + r * block, src + r * block, block);
    if (p == 1) return;
    Algorithm a = algorithm_ == Algorithm::automatic ? Algorithm::direct : algorithm_;
    if (a == Algorithm::direct) {
      direct_alltoall(src, dst, block, tag);
      return;
    }
    if (a == Algorithm::recursive_doubling) {
      alltoall_bruck(src, dst, count, es, tag);
      return;
    }
    // Pairwise exchange: in round k send to r+k and receive from r-k, so
    // every block crosses the network exactly once.
    for (int k = 1; k < p; ++k) {
      int to = (r + k) % p, from = (r - k + p) % p;
      int64_t start = now_us();
      t_.sendrecv(to, tag, src + to * block, block, from, tag, dst + from * block, block);
      trace("sendrecv", start);
    }
  });
}

// Direct variants: every transfer of the collective is posted at once over
// the full mesh, so the whole exchange costs one round of latency. Each
// rank still sends and receives the ring's byte count; what changes is that
// p-1 flows share its link at once instead of one at a time.
void Communicator::direct_allgather(char* out, size_t count, size_t es, uint32_t tag) {
  int p = world(), r = rank();
  size_t block = count * es;
  std::vector<Transport::Send> sends;
  std::vector<Transport::Recv> recvs;
  for (int j = 0; j < p; ++j) {
    if (j == r) continue;
    sends.push_back({j, tag, out + r * block, block});
    recvs.push_back({j, tag, out + j * block, block});
  }
  int64_t start = now_us();
  t_.exchange(sends.data(), sends.size(), recvs.data(), recvs.size());
  trace("exchange", start);
}

// Every rank sends chunk j to rank j at once; each owner adds the p
// contributions in rank order (its own in place), so the result is computed
// once, by one rank.
void Communicator::direct_reduce_scatter(char* work, const std::vector<size_t>& bounds, DataType dt, ReduceOp op,
                                         uint32_t tag) {
  int p = world(), r = rank();
  size_t es = dtype_size(dt), mine = bounds[r + 1] - bounds[r];
  std::vector<char> incoming(p * mine * es);
  std::vector<Transport::Send> sends;
  std::vector<Transport::Recv> recvs;
  for (int j = 0; j < p; ++j) {
    if (j == r) continue;
    sends.push_back({j, tag, work + bounds[j] * es, (bounds[j + 1] - bounds[j]) * es});
    recvs.push_back({j, tag, incoming.data() + j * mine * es, mine * es});
  }
  int64_t start = now_us();
  t_.exchange(sends.data(), sends.size(), recvs.data(), recvs.size());
  trace("exchange", start);
  // Rank order: start from rank 0's contribution so the summation order is
  // fixed whichever rank owns the chunk.
  char* own = work + bounds[r] * es;
  if (mine) {
    std::vector<char> acc(mine * es);
    std::memcpy(acc.data(), r == 0 ? own : incoming.data(), mine * es);
    for (int j = 1; j < p; ++j) reduce_into(acc.data(), j == r ? own : incoming.data() + j * mine * es, mine, dt, op);
    std::memcpy(own, acc.data(), mine * es);
  }
}

void Communicator::direct_alltoall(const char* in, char* out, size_t block, uint32_t tag) {
  int p = world(), r = rank();
  std::vector<Transport::Send> sends;
  std::vector<Transport::Recv> recvs;
  for (int j = 0; j < p; ++j) {
    if (j == r) continue;
    sends.push_back({j, tag, in + j * block, block});
    recvs.push_back({j, tag, out + j * block, block});
  }
  int64_t start = now_us();
  t_.exchange(sends.data(), sends.size(), recvs.data(), recvs.size());
  trace("exchange", start);
}

// Bruck all-gather: rank r keeps its blocks in a buffer rotated so that
// position j holds rank (r+j)'s block. In the step with distance d it sends
// its first min(d, p-d) blocks to r-d and appends as many from r+d, so the
// number of blocks it holds doubles each step: ceil(log2 p) steps for any p.
void Communicator::bruck_allgather(char* out, size_t count, size_t es, uint32_t tag) {
  int p = world(), r = rank();
  size_t block = count * es;
  std::vector<char> tmp(p * block);
  if (block) std::memcpy(tmp.data(), out + r * block, block);
  for (int d = 1; d < p; d <<= 1) {
    size_t blocks = static_cast<size_t>(std::min(d, p - d));
    int64_t start = now_us();
    t_.sendrecv((r - d + p) % p, tag, tmp.data(), blocks * block, (r + d) % p, tag, tmp.data() + d * block,
                blocks * block);
    trace("sendrecv", start);
  }
  for (int j = 0; j < p; ++j) {
    if (block) std::memcpy(out + ((r + j) % p) * block, tmp.data() + j * block, block);
  }
}

// Recursive halving (power-of-two p): each step swaps half of the remaining
// range with the partner across one bit and reduces the half it keeps, so
// after log2(p) steps rank r holds the reduction of chunk r alone.
void Communicator::halving_reduce_scatter(char* work, size_t count, DataType dt, ReduceOp op, uint32_t tag) {
  int p = world(), r = rank();
  size_t es = dtype_size(dt);
  int lo = 0, hi = p;
  scratch_.resize(p / 2 * count * es);
  for (int mask = p / 2; mask >= 1; mask >>= 1) {
    int half = (hi - lo) / 2;
    bool upper = r & mask;
    int keep_lo = upper ? lo + half : lo, send_lo = upper ? lo : lo + half;
    size_t n = static_cast<size_t>(half) * count;
    int64_t start = now_us();
    t_.sendrecv(r ^ mask, tag, work + send_lo * count * es, n * es, r ^ mask, tag, scratch_.data(), n * es);
    trace("sendrecv", start);
    reduce_into(work + keep_lo * count * es, scratch_.data(), n, dt, op);
    lo = keep_lo;
    hi = keep_lo + half;
  }
}

// Bruck all-to-all (Thakur, Rabenseifner & Gropp 2005): rotate the blocks so
// position i holds the block for rank r+i; in the step with distance d send
// every block whose position has bit d set to r+d, receiving into the same
// positions from r-d; finally rank s's block for this rank is at position
// r-s. ceil(log2 p) steps, each moving about half the blocks.
void Communicator::alltoall_bruck(const char* in, char* out, size_t count, size_t es, uint32_t tag) {
  int p = world(), r = rank();
  size_t block = count * es;
  std::vector<char> tmp(p * block), pack(p * block), unpack(p * block);
  for (int i = 0; i < p; ++i) {
    if (block) std::memcpy(tmp.data() + i * block, in + ((r + i) % p) * block, block);
  }
  for (int d = 1; d < p; d <<= 1) {
    size_t n = 0;
    for (int i = 0; i < p; ++i) {
      if (i & d) {
        if (block) std::memcpy(pack.data() + n * block, tmp.data() + i * block, block);
        ++n;
      }
    }
    int64_t start = now_us();
    t_.sendrecv((r + d) % p, tag, pack.data(), n * block, (r - d + p) % p, tag, unpack.data(), n * block);
    trace("sendrecv", start);
    n = 0;
    for (int i = 0; i < p; ++i) {
      if (i & d) {
        if (block) std::memcpy(tmp.data() + i * block, unpack.data() + n * block, block);
        ++n;
      }
    }
  }
  for (int s = 0; s < p; ++s) {
    if (block) std::memcpy(out + s * block, tmp.data() + ((r - s + p) % p) * block, block);
  }
}

// Pipelined chain: root -> root+1 -> ... -> root-1. Data is cut into
// segments (RINGLINK_SEGMENT_BYTES, as for the ring); each middle rank forwards segment k-1 while receiving segment
// k, so for large messages every link streams at once and the time
// approaches size/bandwidth instead of (world-1) * size/bandwidth.
void Communicator::broadcast(void* data, size_t count, DataType dt, int root) {
  // A bad argument fails this call only; inside run() it would abort the job.
  if (root < 0 || root >= world()) throw Error("ringlink: broadcast root " + std::to_string(root) + " out of range");
  run(Collective::broadcast, dt, count, [&](uint32_t tag) {
    int p = world(), r = rank();
    if (p == 1) return;
    size_t es = dtype_size(dt);
    size_t bytes = count * es;
    size_t seg = std::max(es, segment_bytes_ / es * es);
    size_t nseg = (bytes + seg - 1) / seg;
    int v = (r - root + p) % p;  // position in the chain
    int next = (r + 1) % p, prev = (r + p - 1) % p;
    char* buf = static_cast<char*>(data);
    auto seg_len = [&](size_t k) { return std::min(seg, bytes - k * seg); };
    for (size_t k = 0; k <= nseg; ++k) {
      // Root sends segment k; a middle rank forwards the k-1 it already has.
      long send_k = v == p - 1 ? -1 : (v == 0 ? static_cast<long>(k) : static_cast<long>(k) - 1);
      long recv_k = (v == 0 || k == nseg) ? -1 : static_cast<long>(k);
      if (send_k >= static_cast<long>(nseg)) send_k = -1;
      if (send_k < 0 && recv_k < 0) continue;
      t_.sendrecv(send_k < 0 ? -1 : next, tag, send_k < 0 ? nullptr : buf + send_k * seg,
                  send_k < 0 ? 0 : seg_len(send_k), recv_k < 0 ? -1 : prev, tag,
                  recv_k < 0 ? nullptr : buf + recv_k * seg, recv_k < 0 ? 0 : seg_len(recv_k));
    }
  });
}

void Communicator::barrier() {
  run(Collective::barrier, DataType::i32, 1, [&](uint32_t tag) {
    // A one-element ring all-reduce: no rank can finish its last step until
    // every other rank has entered.
    if (world() == 1) return;
    int32_t token = 0;
    std::vector<size_t> bounds(world() + 1);
    for (int i = 0; i <= world(); ++i) bounds[i] = i == world() ? 1 : 0;
    ring_reduce_scatter(reinterpret_cast<char*>(&token), bounds, DataType::i32, ReduceOp::sum, tag);
    ring_allgather(reinterpret_cast<char*>(&token), bounds, 4, tag);
  });
}

}  // namespace ringlink
