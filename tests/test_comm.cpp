#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <random>
#include <vector>

#include "ringlink/comm.hpp"
#include "test_util.hpp"

using namespace ringlink;
using namespace ringlink::test;

namespace {

// Small integer values keep float sums exact, so results can be compared
// with ==. Rounding behaviour gets its own test (BitwiseIdenticalAcrossRanks).
template <typename T>
T value(int rank, size_t i) {
  return static_cast<T>(static_cast<int64_t>((rank * 7919 + i * 31) % 201) - 100);
}

template <typename T>
T reduce_ref(int world, size_t i, ReduceOp op) {
  T acc = value<T>(0, i);
  for (int r = 1; r < world; ++r) {
    T v = value<T>(r, i);
    acc = op == ReduceOp::sum ? acc + v : op == ReduceOp::max ? std::max(acc, v) : std::min(acc, v);
  }
  return acc;
}

const std::vector<int> kWorlds = {1, 2, 3, 5, 8};

std::vector<size_t> counts_for(int world) {
  return {0, 1, static_cast<size_t>(world - 1), static_cast<size_t>(world) + 1, 1000, 100'003};
}

template <typename T>
void check_allreduce(DataType dt) {
  for (int world : kWorlds) {
    uint16_t port = free_port();
    rethrow_first(run_world(world, [&](int r) {
      Communicator c(options(r, world, port));
      for (ReduceOp op : {ReduceOp::sum, ReduceOp::max, ReduceOp::min}) {
        for (size_t n : counts_for(world)) {
          std::vector<T> data(n);
          for (size_t i = 0; i < n; ++i) data[i] = value<T>(r, i);
          c.allreduce(data.data(), n, dt, op);
          for (size_t i = 0; i < n; ++i) {
            ASSERT_EQ(data[i], reduce_ref<T>(world, i, op))
                << "world=" << world << " n=" << n << " i=" << i << " op=" << int(op);
          }
        }
      }
    }));
  }
}

}  // namespace

TEST(Allreduce, Float32) { check_allreduce<float>(DataType::f32); }
TEST(Allreduce, Float64) { check_allreduce<double>(DataType::f64); }
TEST(Allreduce, Int32) { check_allreduce<int32_t>(DataType::i32); }
TEST(Allreduce, Int64) { check_allreduce<int64_t>(DataType::i64); }

TEST(Allreduce, IntegerSumWrapsInsteadOfUndefinedBehaviour) {
  uint16_t port = free_port();
  rethrow_first(run_world(2, [&](int r) {
    Communicator c(options(r, 2, port));
    int32_t x = INT32_MAX;
    c.allreduce(&x, 1, DataType::i32, ReduceOp::sum);
    ASSERT_EQ(x, -2);  // two's complement wrap of 2 * INT32_MAX
  }));
}

TEST(Allreduce, BitwiseIdenticalAcrossRanks) {
  // Random floats make the sum order-dependent. Ranks must still agree to
  // the bit, or data-parallel model replicas slowly drift apart.
  const int world = 5;
  const size_t n = 4099;
  uint16_t port = free_port();
  std::vector<std::vector<float>> results(world);
  rethrow_first(run_world(world, [&](int r) {
    Communicator c(options(r, world, port));
    std::mt19937 rng(r);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<float> data(n);
    for (float& x : data) x = dist(rng);
    c.allreduce(data.data(), n, DataType::f32, ReduceOp::sum);
    results[r] = data;
  }));
  for (int r = 1; r < world; ++r) {
    ASSERT_EQ(std::memcmp(results[0].data(), results[r].data(), n * sizeof(float)), 0) << "rank " << r;
  }
}

TEST(ReduceScatter, EachRankGetsItsSlice) {
  for (int world : kWorlds) {
    uint16_t port = free_port();
    rethrow_first(run_world(world, [&](int r) {
      Communicator c(options(r, world, port));
      for (size_t n : {size_t{0}, size_t{1}, size_t{777}}) {
        std::vector<int32_t> in(n * world), out(n, -1);
        for (size_t i = 0; i < in.size(); ++i) in[i] = value<int32_t>(r, i);
        c.reduce_scatter(in.data(), out.data(), n, DataType::i32, ReduceOp::sum);
        for (size_t i = 0; i < n; ++i) ASSERT_EQ(out[i], (reduce_ref<int32_t>(world, r * n + i, ReduceOp::sum)));
      }
    }));
  }
}

TEST(Allgather, EveryRankGetsEverything) {
  for (int world : kWorlds) {
    uint16_t port = free_port();
    rethrow_first(run_world(world, [&](int r) {
      Communicator c(options(r, world, port));
      for (size_t n : {size_t{0}, size_t{1}, size_t{777}}) {
        std::vector<int64_t> in(n), out(n * world, -1);
        for (size_t i = 0; i < n; ++i) in[i] = value<int64_t>(r, i);
        c.allgather(in.data(), out.data(), n, DataType::i64);
        for (int src = 0; src < world; ++src) {
          for (size_t i = 0; i < n; ++i) ASSERT_EQ(out[src * n + i], value<int64_t>(src, i));
        }
      }
    }));
  }
}

TEST(Broadcast, FromEveryRootAcrossSegmentBoundaries) {
  for (int world : kWorlds) {
    uint16_t port = free_port();
    rethrow_first(run_world(world, [&](int r) {
      Communicator c(options(r, world, port));
      // 600k floats = 2.4 MB: several 1 MB segments plus a partial one.
      for (size_t n : {size_t{0}, size_t{3}, size_t{600'000}}) {
        for (int root = 0; root < world; ++root) {
          std::vector<float> data(n, -1.f);
          if (r == root) for (size_t i = 0; i < n; ++i) data[i] = value<float>(root, i);
          c.broadcast(data.data(), n, DataType::f32, root);
          for (size_t i = 0; i < n; ++i) ASSERT_EQ(data[i], value<float>(root, i));
        }
      }
    }));
  }
}

TEST(Barrier, NoRankLeavesBeforeAllArrive) {
  const int world = 4;
  uint16_t port = free_port();
  std::atomic<int> arrived{0};
  rethrow_first(run_world(world, [&](int r) {
    Communicator c(options(r, world, port));
    std::this_thread::sleep_for(std::chrono::milliseconds(50 * r));
    arrived++;
    c.barrier();
    ASSERT_EQ(arrived.load(), world);
  }));
}

TEST(Mismatch, DifferentCollectivesFailFastWithBothNames) {
  uint16_t port = free_port();
  std::vector<std::string> messages(2);
  auto errors = run_world(2, [&](int r) {
    Communicator c(options(r, 2, port, 2000));
    std::vector<float> buf(8);
    std::vector<float> out(16);
    try {
      if (r == 0) c.allreduce(buf.data(), 8, DataType::f32, ReduceOp::sum);
      else c.allgather(buf.data(), out.data(), 8, DataType::f32);
    } catch (const Error& e) {
      messages[r] = e.what();
      throw;
    }
  });
  ASSERT_TRUE(errors[0] || errors[1]);
  std::string all = messages[0] + messages[1];
  EXPECT_NE(all.find("allreduce #0"), std::string::npos) << all;
  EXPECT_NE(all.find("allgather #0"), std::string::npos) << all;
}

TEST(Mismatch, DifferentCountsAreReported) {
  uint16_t port = free_port();
  std::vector<std::string> messages(2);
  run_world(2, [&](int r) {
    Communicator c(options(r, 2, port, 2000));
    std::vector<float> buf(100);
    try {
      c.allreduce(buf.data(), r == 0 ? 100 : 50, DataType::f32, ReduceOp::sum);
    } catch (const Error& e) {
      messages[r] = e.what();
    }
  });
  std::string all = messages[0] + messages[1];
  EXPECT_NE(all.find("sizes differ"), std::string::npos) << all;
}

TEST(FlightRecorder, KeepsRecentHistoryAndMarksFailure) {
  uint16_t port = free_port();
  run_world(2, [&](int r) {
    Communicator c(options(r, 2, port, 2000));
    int32_t x = 1;
    for (int i = 0; i < 70; ++i) {
      x = 1;
      c.allreduce(&x, 1, DataType::i32, ReduceOp::sum);
    }
    auto h = c.history();
    ASSERT_EQ(h.size(), 64u);  // bounded
    EXPECT_EQ(h.back().seq, 69u);
    EXPECT_EQ(h.back().state, Record::done);
    if (r == 0) {
      EXPECT_THROW(c.allreduce(&x, 1, DataType::i32, ReduceOp::sum), Error);  // rank 1 has left
      EXPECT_EQ(c.history().back().state, Record::failed);
      EXPECT_THROW(c.barrier(), Error);  // broken communicators refuse further work
    }
  });
}
