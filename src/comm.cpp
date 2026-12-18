#include "ringlink/comm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace ringlink {
namespace {

// Broadcast forwards in segments so a middle rank can pass segment k on
// while segment k+1 is still arriving.
constexpr size_t kBroadcastSegmentBytes = 1 << 20;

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
    case ReduceOp::max:
      for (size_t i = 0; i < n; ++i) dst[i] = std::max(dst[i], src[i]);
      break;
    case ReduceOp::min:
      for (size_t i = 0; i < n; ++i) dst[i] = std::min(dst[i], src[i]);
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

Communicator::Communicator(const Options& opts) : t_(opts) {}

// Every frame of a collective carries (sequence number, operation, dtype),
// and the receiver checks it. Two ranks that disagree on what they are
// doing (the usual cause of hung collectives) fail fast with a message
// naming both operations, instead of silently mixing buffers or hanging.
uint32_t Communicator::make_tag(uint32_t seq, Collective op, DataType dt) {
  return (seq & 0xFFFFFF) << 8 | static_cast<uint32_t>(op) << 4 | static_cast<uint32_t>(dt);
}

template <typename F>
void Communicator::run(Collective op, DataType dt, size_t count, F&& body) {
  if (broken_) throw Error("ringlink: communicator unusable after an earlier failure");
  uint32_t seq = seq_++;
  Record& rec = records_[recorded_++ % records_.size()];
  rec = {seq, op, dt, count, Record::running};
  try {
    body(make_tag(seq, op, dt));
    rec.state = Record::done;
  } catch (const MismatchError& e) {
    rec.state = Record::failed;
    broken_ = true;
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
  size_t max_chunk = 0;
  for (int i = 0; i < p; ++i) max_chunk = std::max(max_chunk, bounds[i + 1] - bounds[i]);
  scratch_.resize(max_chunk * es);
  for (int s = 0; s < p - 1; ++s) {
    int si = ((r - s - 1) % p + p) % p;
    int ri = ((r - s - 2) % p + p) % p;
    size_t sn = bounds[si + 1] - bounds[si], rn = bounds[ri + 1] - bounds[ri];
    t_.sendrecv(right, tag, buf + bounds[si] * es, sn * es, left, tag, scratch_.data(), rn * es);
    reduce_into(buf + bounds[ri] * es, scratch_.data(), rn, dt, op);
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
    t_.sendrecv(right, tag, buf + bounds[si] * es, (bounds[si + 1] - bounds[si]) * es, left, tag,
                buf + bounds[ri] * es, (bounds[ri + 1] - bounds[ri]) * es);
  }
}

void Communicator::allreduce(void* data, size_t count, DataType dt, ReduceOp op) {
  run(Collective::allreduce, dt, count, [&](uint32_t tag) {
    int p = world();
    if (p == 1) return;
    // Counts need not divide evenly: chunk i is [count*i/p, count*(i+1)/p).
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i / p;
    char* buf = static_cast<char*>(data);
    ring_reduce_scatter(buf, bounds, dt, op, tag);
    ring_allgather(buf, bounds, dtype_size(dt), tag);
  });
}

void Communicator::reduce_scatter(const void* in, void* out, size_t count, DataType dt, ReduceOp op) {
  run(Collective::reduce_scatter, dt, count, [&](uint32_t tag) {
    int p = world();
    size_t es = dtype_size(dt);
    std::vector<char> work(count * p * es);
    if (count) std::memcpy(work.data(), in, work.size());
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i;
    if (p > 1) ring_reduce_scatter(work.data(), bounds, dt, op, tag);
    if (count) std::memcpy(out, work.data() + bounds[rank()] * es, count * es);
  });
}

void Communicator::allgather(const void* in, void* out, size_t count, DataType dt) {
  run(Collective::allgather, dt, count, [&](uint32_t tag) {
    int p = world();
    size_t es = dtype_size(dt);
    char* buf = static_cast<char*>(out);
    if (count) std::memmove(buf + count * rank() * es, in, count * es);
    std::vector<size_t> bounds(p + 1);
    for (int i = 0; i <= p; ++i) bounds[i] = count * i;
    if (p > 1) ring_allgather(buf, bounds, es, tag);
  });
}

// Pipelined chain: root -> root+1 -> ... -> root-1. Data is cut into
// segments; each middle rank forwards segment k-1 while receiving segment
// k, so for large messages every link streams at once and the time
// approaches size/bandwidth instead of (world-1) * size/bandwidth.
void Communicator::broadcast(void* data, size_t count, DataType dt, int root) {
  run(Collective::broadcast, dt, count, [&](uint32_t tag) {
    int p = world(), r = rank();
    if (root < 0 || root >= p) throw Error("ringlink: broadcast root " + std::to_string(root) + " out of range");
    if (p == 1) return;
    size_t es = dtype_size(dt);
    size_t bytes = count * es;
    size_t seg = std::max(es, kBroadcastSegmentBytes / es * es);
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
