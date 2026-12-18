// Collective operations over a Transport.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ringlink/transport.hpp"

namespace ringlink {

enum class DataType : uint8_t { f32 = 1, f64 = 2, i32 = 3, i64 = 4 };
enum class ReduceOp : uint8_t { sum = 1, max = 2, min = 3 };
enum class Collective : uint8_t { allreduce = 1, reduce_scatter = 2, allgather = 3, broadcast = 4, barrier = 5 };

size_t dtype_size(DataType dt);
const char* to_string(DataType dt);
const char* to_string(Collective c);

// dst[i] = op(dst[i], src[i]) for i < count.
void reduce_into(void* dst, const void* src, size_t count, DataType dt, ReduceOp op);

// One entry of the flight recorder: what this rank was doing, and whether
// it finished. Dumped on failure so ranks' histories can be lined up.
struct Record {
  uint32_t seq;
  Collective op;
  DataType dtype;
  size_t count;
  enum State : uint8_t { running, done, failed } state;
};

class Communicator {
 public:
  explicit Communicator(const Options& opts);

  int rank() const { return t_.rank(); }
  int world() const { return t_.world(); }

  // Every rank ends with the elementwise reduction of everyone's data.
  void allreduce(void* data, size_t count, DataType dt, ReduceOp op);
  // in: count * world elements; out: this rank's `count`-element slice of
  // the reduction (slice r goes to rank r).
  void reduce_scatter(const void* in, void* out, size_t count, DataType dt, ReduceOp op);
  // in: count elements; out: count * world, rank r's data at slot r.
  void allgather(const void* in, void* out, size_t count, DataType dt);
  // Every rank ends with root's data.
  void broadcast(void* data, size_t count, DataType dt, int root);
  void barrier();

  // Most recent collectives, oldest first.
  std::vector<Record> history() const;

 private:
  // Runs body() as collective #seq, recording it; on failure marks the
  // communicator broken, dumps the history and rethrows with context.
  template <typename F>
  void run(Collective op, DataType dt, size_t count, F&& body);
  static uint32_t make_tag(uint32_t seq, Collective op, DataType dt);
  std::string dump_history() const;

  void ring_reduce_scatter(char* buf, const std::vector<size_t>& bounds, DataType dt, ReduceOp op, uint32_t tag);
  void ring_allgather(char* buf, const std::vector<size_t>& bounds, size_t esize, uint32_t tag);

  Transport t_;
  uint32_t seq_ = 0;
  bool broken_ = false;
  std::vector<char> scratch_;
  std::array<Record, 64> records_{};
  size_t recorded_ = 0;
};

}  // namespace ringlink
