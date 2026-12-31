#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdio>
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
  for (Algorithm algo : {Algorithm::ring, Algorithm::recursive_doubling, Algorithm::direct})
  for (int world : kWorlds) {
    uint16_t port = free_port();
    rethrow_first(run_world(world, [&](int r) {
      Communicator c(options(r, world, port, 10000, algo));
      for (ReduceOp op : {ReduceOp::sum, ReduceOp::max, ReduceOp::min}) {
        for (size_t n : counts_for(world)) {
          std::vector<T> data(n);
          for (size_t i = 0; i < n; ++i) data[i] = value<T>(r, i);
          c.allreduce(data.data(), n, dt, op);
          for (size_t i = 0; i < n; ++i) {
            ASSERT_EQ(data[i], reduce_ref<T>(world, i, op)) << to_string(algo) << " world=" << world
                                                           << " n=" << n << " i=" << i << " op=" << int(op);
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

class BitwiseAgreement : public ::testing::TestWithParam<std::tuple<Algorithm, int>> {};

INSTANTIATE_TEST_SUITE_P(Allreduce, BitwiseAgreement,
                         ::testing::Combine(::testing::Values(Algorithm::ring, Algorithm::recursive_doubling,
                                                              Algorithm::direct),
                                            ::testing::Values(5, 6, 8)));

TEST_P(BitwiseAgreement, IdenticalAcrossRanks) {
  // Random floats make the sum order-dependent. Ranks must still agree to
  // the bit, or data-parallel model replicas slowly drift apart.
  auto [algo, world] = GetParam();
  const size_t n = 4099;
  uint16_t port = free_port();
  std::vector<std::vector<float>> results(world);
  rethrow_first(run_world(world, [&](int r) {
    Communicator c(options(r, world, port, 10000, algo));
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
      // 600k floats = 2.4 MB: several 256 KB segments plus a partial one.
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

TEST(Allreduce, ManySmallUnevenSegments) {
  // 20-byte segments over chunks of 333-334 floats: many segments per step,
  // a partial last segment, and send/recv chunks of different lengths.
  const int world = 3;
  uint16_t port = free_port();
  rethrow_first(run_world(world, [&](int r) {
    Options o = options(r, world, port, 10000, Algorithm::ring);
    o.segment_bytes = 20;
    Communicator c(o);
    std::vector<float> data(1000);
    for (size_t i = 0; i < data.size(); ++i) data[i] = value<float>(r, i);
    c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
    for (size_t i = 0; i < data.size(); ++i) ASSERT_EQ(data[i], (reduce_ref<float>(world, i, ReduceOp::sum)));
    c.barrier();
  }));
}

TEST(CostModel, LatencyBoundPicksDoublingBandwidthBoundPicksRing) {
  // Roughly the emulated 1 Gbit/s cluster: 120 us latency, 8 ns/byte.
  CostModel m{120e-6, 8e-9, 2e-10};
  EXPECT_LT(m.recursive_doubling(1024, 8), m.ring(1024, 8));
  EXPECT_LT(m.ring(16 << 20, 8), m.recursive_doubling(16 << 20, 8));
  // Ring's latency term is 2(p-1) alpha; doubling's is log2(p) alpha.
  EXPECT_NEAR(m.ring(0, 8), 14 * 120e-6, 1e-12);
  EXPECT_NEAR(m.recursive_doubling(0, 8), 3 * 120e-6, 1e-12);
  // Non-power-of-two: 4 doubling steps plus fold and unfold.
  EXPECT_NEAR(m.recursive_doubling(0, 6), 4 * 120e-6, 1e-12);
  EXPECT_EQ(m.ring(123, 1), 0);
}

TEST(CostModel, CalibratedModelIsIdenticalOnEveryRank) {
  const int world = 4;
  uint16_t port = free_port();
  std::vector<CostModel> models(world);
  std::vector<std::vector<Algorithm>> picks(world);
  rethrow_first(run_world(world, [&](int r) {
    Communicator c(options(r, world, port));
    models[r] = c.model();
    for (size_t bytes = 1; bytes <= (64u << 20); bytes *= 2) picks[r].push_back(c.choose(bytes));
  }));
  EXPECT_GT(models[0].alpha, 0);
  EXPECT_GT(models[0].beta, 0);
  for (int r = 1; r < world; ++r) {
    EXPECT_EQ(models[r].alpha, models[0].alpha);
    EXPECT_EQ(models[r].beta, models[0].beta);
    EXPECT_EQ(models[r].gamma, models[0].gamma);
    EXPECT_EQ(picks[r], picks[0]);  // otherwise ranks would run different algorithms
  }
}

TEST(Trace, WritesChromeTraceJson) {
  std::string prefix = ::testing::TempDir() + "ringlink_trace_test";
  uint16_t port = free_port();
  rethrow_first(run_world(2, [&](int r) {
    Options o = options(r, 2, port, 10000, Algorithm::ring);
    o.trace_path = prefix;
    Communicator c(o);
    std::vector<float> data(1000, 1.f);
    c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
  }));
  for (int r = 0; r < 2; ++r) {
    std::string path = prefix + ".rank" + std::to_string(r) + ".json";
    FILE* f = std::fopen(path.c_str(), "r");
    ASSERT_NE(f, nullptr) << path;
    std::string text(1 << 16, '\0');
    text.resize(std::fread(text.data(), 1, text.size(), f));
    std::fclose(f);
    std::remove(path.c_str());
    EXPECT_EQ(text.rfind("{\"traceEvents\":[", 0), 0u);
    EXPECT_NE(text.find("\"name\":\"allreduce\""), std::string::npos);
    EXPECT_NE(text.find("\"name\":\"reduce\""), std::string::npos);
  }
}

TEST(Abort, FailurePropagatesInsteadOfEachRankWaitingOutItsTimeout) {
  // Rank 2 never joins the all-reduce. Rank 0 (receiving from rank 2) has a
  // 300 ms deadline; rank 1 (receiving from rank 0) has 20 s. When rank 0
  // gives up it aborts, so rank 1 must fail within a few hundred ms too.
  uint16_t port = free_port();
  std::vector<double> failed_after_ms(3, -1);
  auto errors = run_world(3, [&](int r) {
    Communicator c(options(r, 3, port, r == 0 ? 300 : 20000, Algorithm::ring));
    if (r == 2) {
      std::this_thread::sleep_for(std::chrono::seconds(2));
      return;
    }
    std::vector<float> data(1 << 16, 1.f);
    auto start = std::chrono::steady_clock::now();
    try {
      c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
    } catch (...) {
      failed_after_ms[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      // Stay alive: only an explicit abort, not this rank exiting and
      // closing its sockets, may tell rank 1.
      std::this_thread::sleep_for(std::chrono::seconds(3));
      throw;
    }
  });
  ASSERT_TRUE(errors[0]);
  ASSERT_TRUE(errors[1]);
  EXPECT_LT(failed_after_ms[1], 1500) << "rank 1 waited for its own timeout";
}

TEST(Allreduce, MaxAndMinPropagateNaNOnEveryRank) {
  // Like torch.max: a NaN anywhere wins. std::max alone keeps or drops it
  // depending on argument order, so doubling partners could disagree.
  for (Algorithm algo : {Algorithm::ring, Algorithm::recursive_doubling}) {
    for (ReduceOp op : {ReduceOp::max, ReduceOp::min}) {
      uint16_t port = free_port();
      rethrow_first(run_world(4, [&](int r) {
        Communicator c(options(r, 4, port, 10000, algo));
        std::vector<float> data(8, static_cast<float>(r));
        if (r == 2) data[3] = NAN;
        c.allreduce(data.data(), data.size(), DataType::f32, op);
        ASSERT_TRUE(std::isnan(data[3])) << to_string(algo);
        ASSERT_EQ(data[0], op == ReduceOp::max ? 3.f : 0.f);
      }));
    }
  }
}

TEST(Broadcast, BadRootFailsTheCallButNotTheCommunicator) {
  uint16_t port = free_port();
  rethrow_first(run_world(2, [&](int r) {
    Communicator c(options(r, 2, port));
    float x = 1.f;
    EXPECT_THROW(c.broadcast(&x, 1, DataType::f32, 5), Error);
    c.allreduce(&x, 1, DataType::f32, ReduceOp::sum);  // still usable
    ASSERT_EQ(x, 2.f);
  }));
}
TEST(Bf16, RoundsToNearestEvenAndKeepsSpecials) {
  auto round_trip = [](float x) {
    uint16_t h;
    float y;
    to_bf16(&h, &x, 1);
    from_bf16(&y, &h, 1);
    return y;
  };
  EXPECT_EQ(round_trip(1.0f), 1.0f);    // representable: exact
  EXPECT_EQ(round_trip(-3.5f), -3.5f);
  // 1 + 2^-8 is exactly halfway between bf16 neighbours 1 and 1 + 2^-7:
  // ties go to the even one (1.0).
  EXPECT_EQ(round_trip(1.0f + 1.0f / 256), 1.0f);
  EXPECT_EQ(round_trip(1.0f + 3.0f / 256), 1.0f + 4.0f / 256);  // tie, rounds up to even
  EXPECT_EQ(round_trip(INFINITY), INFINITY);
  EXPECT_TRUE(std::isnan(round_trip(NAN)));
}

TEST(Bf16, CompressedAllreduceIsCloseAndBitwiseIdentical) {
  for (int world : {3, 5, 8}) {
    const size_t n = 100'003;
    uint16_t port = free_port();
    std::vector<std::vector<float>> results(world), inputs(world);
    for (int r = 0; r < world; ++r) {
      std::mt19937 rng(r);
      std::uniform_real_distribution<float> dist(-1, 1);
      inputs[r].resize(n);
      for (float& x : inputs[r]) x = dist(rng);
    }
    rethrow_first(run_world(world, [&](int r) {
      Options o = options(r, world, port, 10000, Algorithm::ring);
      o.compress_bf16 = true;
      o.segment_bytes = 4096;  // many segments per chunk
      Communicator c(o);
      std::vector<float> data = inputs[r];
      c.allreduce(data.data(), n, DataType::f32, ReduceOp::sum);
      results[r] = data;
    }));
    for (int r = 1; r < world; ++r) {
      ASSERT_EQ(std::memcmp(results[0].data(), results[r].data(), n * 4), 0) << "world " << world << " rank " << r;
    }
    // Each of the p-1 hops and the owner's final rounding round to bf16
    // once. bf16 keeps 8 significant bits, so each rounding is off by at
    // most 2^-8 relative, applied to partial sums no larger than the sum
    // of magnitudes: p roundings in all.
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
      double exact = 0, magnitude = 0;
      for (int r = 0; r < world; ++r) {
        exact += inputs[r][i];
        magnitude += std::abs(inputs[r][i]);
      }
      double bound = world * std::ldexp(1.0, -8) * magnitude + 1e-6;
      worst = std::max(worst, std::abs(results[0][i] - exact) / bound);
      ASSERT_LE(std::abs(results[0][i] - exact), bound) << "world " << world << " i " << i;
    }
    EXPECT_GT(worst, 0.01) << "suspiciously exact: was anything compressed?";
  }
}

TEST(Bf16, OnlyFloat32IsCompressed) {
  uint16_t port = free_port();
  rethrow_first(run_world(3, [&](int r) {
    Options o = options(r, 3, port, 10000, Algorithm::ring);
    o.compress_bf16 = true;
    Communicator c(o);
    std::vector<int64_t> big(1000, (int64_t{1} << 40) + r);  // not representable in bf16
    c.allreduce(big.data(), big.size(), DataType::i64, ReduceOp::sum);
    for (int64_t v : big) ASSERT_EQ(v, 3 * (int64_t{1} << 40) + 3);
  }));
}

TEST(Bf16, RanksDisagreeingOnCompressionFailFast) {
  uint16_t port = free_port();
  std::vector<std::string> messages(2);
  run_world(2, [&](int r) {
    Options o = options(r, 2, port, 2000, Algorithm::ring);
    o.compress_bf16 = r == 0;
    Communicator c(o);
    std::vector<float> data(1000, 1.f);
    try {
      c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
    } catch (const Error& e) {
      messages[r] = e.what();
    }
  });
  EXPECT_NE((messages[0] + messages[1]).find("sizes differ"), std::string::npos);
}

TEST(CostModel, DeterministicModeUsesThePinnedModel) {
  // The algorithm for a size must not depend on a startup measurement:
  // a size near the crossover could otherwise flip between runs.
  uint16_t port = free_port();
  rethrow_first(run_world(3, [&](int r) {
    Options o = options(r, 3, port);
    o.deterministic = true;
    Communicator c(o);
    EXPECT_EQ(c.model().alpha, CostModel::pinned().alpha);
    EXPECT_EQ(c.model().beta, CostModel::pinned().beta);
    EXPECT_EQ(c.choose(1024), Algorithm::direct);
    EXPECT_EQ(c.choose(16 << 20), Algorithm::ring);
    float x = 1.f;
    c.allreduce(&x, 1, DataType::f32, ReduceOp::sum);
    ASSERT_EQ(x, 3.f);
  }));
}

TEST(Int8, QuantizeKeepsBlockMaxAndHalfStepError) {
  std::vector<float> x(600);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.1 * i) * (i < 256 ? 1.0f : 50.0f);
  std::vector<uint8_t> packed(int8_packed_bytes(x.size()));
  quantize_int8(packed.data(), x.data(), x.size());
  std::vector<float> y(x.size());
  dequantize_int8(y.data(), packed.data(), x.size());
  for (size_t b = 0; b * kInt8Block < x.size(); ++b) {
    size_t lo = b * kInt8Block, hi = std::min(x.size(), lo + kInt8Block);
    float max = 0;
    for (size_t i = lo; i < hi; ++i) max = std::max(max, std::abs(x[i]));
    for (size_t i = lo; i < hi; ++i) ASSERT_LE(std::abs(y[i] - x[i]), max / 127 / 2 * 1.0001f) << i;
  }
  std::vector<float> zeros(10, 0.f), out(10, 1.f);
  std::vector<uint8_t> pz(int8_packed_bytes(10));
  quantize_int8(pz.data(), zeros.data(), 10);
  dequantize_int8(out.data(), pz.data(), 10);
  for (float v : out) ASSERT_EQ(v, 0.f);  // an all-zero block has scale 0, not NaN
}

TEST(Int8, CompressedAllreduceIsCloseAndBitwiseIdentical) {
  for (int world : {3, 5, 8}) {
    const size_t n = 50'001;
    uint16_t port = free_port();
    std::vector<std::vector<float>> results(world), inputs(world);
    for (int r = 0; r < world; ++r) {
      std::mt19937 rng(r);
      std::uniform_real_distribution<float> dist(-1, 1);
      inputs[r].resize(n);
      for (float& x : inputs[r]) x = dist(rng);
    }
    rethrow_first(run_world(world, [&](int r) {
      Options o = options(r, world, port, 10000, Algorithm::ring);
      o.compress_int8 = true;
      Communicator c(o);
      std::vector<float> data = inputs[r];
      c.allreduce(data.data(), n, DataType::f32, ReduceOp::sum);
      results[r] = data;
    }));
    for (int r = 1; r < world; ++r) {
      ASSERT_EQ(std::memcmp(results[0].data(), results[r].data(), n * 4), 0) << "world " << world << " rank " << r;
    }
    // Each sender's chunk is rounded once and the owner's sum once: p
    // roundings of at most half a step (block max / 127 / 2) each.
    for (size_t i = 0; i < n; ++i) {
      double exact = 0;
      for (int r = 0; r < world; ++r) exact += inputs[r][i];
      ASSERT_LE(std::abs(results[0][i] - exact), (world + 1) * world / 127.0 / 2 + 1e-5) << "world " << world << " i " << i;
    }
  }
}

TEST(Int8, ErrorFeedbackRemovesTheBias) {
  // One large value per block forces a coarse scale, so small values round
  // to zero on every call. Without error feedback their contribution is
  // lost every time; with it the leftover is carried into the next call,
  // so the average over many calls converges to the exact sum.
  const int world = 3, calls = 200;
  const size_t n = 300;
  for (bool ef : {true, false}) {
    uint16_t port = free_port();
    std::vector<double> mean_error(world);
    rethrow_first(run_world(world, [&](int r) {
      Options o = options(r, world, port, 10000, Algorithm::ring);
      o.compress_int8 = true;
      o.error_feedback = ef;
      Communicator c(o);
      std::vector<float> data(n);
      double sum = 0;
      for (int k = 0; k < calls; ++k) {
        for (size_t i = 0; i < n; ++i) data[i] = i % 100 == 0 ? 127.f : 0.3f;
        c.allreduce(data.data(), n, DataType::f32, ReduceOp::sum);
        sum += data[1];  // exact value: 0.3 * world
      }
      mean_error[r] = std::abs(sum / calls - 0.3 * world);
    }));
    if (ef) EXPECT_LT(mean_error[0], 0.02) << "with error feedback";
    else EXPECT_GT(mean_error[0], 0.5) << "without error feedback the small values vanish";
  }
}

TEST(Int8, OnlyFloatSumIsCompressed) {
  uint16_t port = free_port();
  rethrow_first(run_world(3, [&](int r) {
    Options o = options(r, 3, port, 10000, Algorithm::ring);
    o.compress_int8 = true;
    Communicator c(o);
    std::vector<float> x(1000, static_cast<float>(r) + 0.123f);
    c.allreduce(x.data(), x.size(), DataType::f32, ReduceOp::max);  // max is exact
    for (float v : x) ASSERT_EQ(v, 2.123f);
    std::vector<int64_t> big(1000, (int64_t{1} << 40) + r);
    c.allreduce(big.data(), big.size(), DataType::i64, ReduceOp::sum);
    for (int64_t v : big) ASSERT_EQ(v, 3 * (int64_t{1} << 40) + 3);
  }));
}

class BothVariants : public ::testing::TestWithParam<std::tuple<Algorithm, int>> {};
INSTANTIATE_TEST_SUITE_P(Collectives, BothVariants,
                         ::testing::Combine(::testing::Values(Algorithm::ring, Algorithm::recursive_doubling,
                                                              Algorithm::direct),
                                            ::testing::Values(1, 2, 3, 4, 5, 7, 8)));

// ring forces each collective's bandwidth-optimal variant, recursive
// doubling its latency-optimal one (Bruck all-gather, recursive-halving
// reduce-scatter, Bruck all-to-all). Both must give the reference answer.
TEST_P(BothVariants, AllgatherReduceScatterAlltoall) {
  auto [algo, world] = GetParam();
  uint16_t port = free_port();
  rethrow_first(run_world(world, [&, algo = algo, world = world](int r) {
    Communicator c(options(r, world, port, 10000, algo));
    for (size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{1000}}) {
      std::vector<int32_t> in(n), gathered(n * world, -1);
      for (size_t i = 0; i < n; ++i) in[i] = value<int32_t>(r, i);
      c.allgather(in.data(), gathered.data(), n, DataType::i32);
      for (int src = 0; src < world; ++src)
        for (size_t i = 0; i < n; ++i) ASSERT_EQ(gathered[src * n + i], value<int32_t>(src, i)) << "allgather";

      std::vector<int32_t> full(n * world), mine(n, -1);
      for (size_t i = 0; i < full.size(); ++i) full[i] = value<int32_t>(r, i);
      c.reduce_scatter(full.data(), mine.data(), n, DataType::i32, ReduceOp::sum);
      for (size_t i = 0; i < n; ++i) ASSERT_EQ(mine[i], (reduce_ref<int32_t>(world, r * n + i, ReduceOp::sum))) << "reduce_scatter";

      // all-to-all: rank r sends block d to rank d; block value encodes (src, dst, i).
      std::vector<int32_t> send(n * world), recv(n * world, -1);
      for (int d = 0; d < world; ++d)
        for (size_t i = 0; i < n; ++i) send[d * n + i] = static_cast<int32_t>((r * 100 + d) * 10000 + i);
      c.alltoall(send.data(), recv.data(), n, DataType::i32);
      for (int s = 0; s < world; ++s)
        for (size_t i = 0; i < n; ++i) ASSERT_EQ(recv[s * n + i], static_cast<int32_t>((s * 100 + r) * 10000 + i)) << "alltoall";
    }
  }));
}

TEST(CostModel, DirectWinsWhileAChunkTakesUnderTwoLatencies) {
  CostModel m{100e-6, 8e-9, 2e-10};
  EXPECT_TRUE(m.direct_wins(8 << 10));    // 66 us to send: direct
  EXPECT_FALSE(m.direct_wins(32 << 10));  // 262 us: ring
}

// With slow ranks the alternative to direct is slow_allreduce, whose
// crossover depends on the slow link. Winners as measured on 8 ranks.
TEST(CostModel, DirectVersusRoutingAroundFollowsTheSlowLink) {
  CostModel m{115e-6, 8.15e-9, 5e-11};
  EXPECT_TRUE(m.direct_beats_slow_path(64 << 10, 8, 1, 16e-9));   // 2x slower: 1.64 vs 1.86 ms
  EXPECT_TRUE(m.direct_beats_slow_path(64 << 10, 8, 1, 29e-9));   // 4x: 3.06 vs 3.14 ms
  EXPECT_FALSE(m.direct_beats_slow_path(64 << 10, 8, 1, 61e-9));  // 8x: 6.41 vs 4.36 ms
  EXPECT_TRUE(m.direct_beats_slow_path(16 << 10, 8, 1, 61e-9));   // 0.69 vs 1.80 ms
  EXPECT_FALSE(m.direct_beats_slow_path(256 << 10, 8, 1, 29e-9)); // 14.4 vs 9.5 ms
}

// M13: with slow ranks the fast ranks ring among themselves and each slow
// rank sends its data once and receives the result once. Small segments
// force many pipeline stages; every rank must get the reference answer and
// floats must agree to the bit. Sets include two slow ranks and a single
// fast rank (the ring degenerates to a hub).
TEST(SlowRank, AllreduceMatchesReferenceAndRanksAgree) {
  const std::vector<std::pair<int, std::vector<int>>> cases = {
      {3, {0}}, {3, {2}}, {3, {0, 2}}, {4, {1}}, {5, {1, 3}}, {5, {4}}, {8, {3}}, {8, {7, 0}}, {8, {2, 3, 4}}};  // {7, 0}: unsorted, as a user may write it
  for (bool down : {false, true})
  for (const auto& [world, slow] : cases) {
    uint16_t port = free_port();
    std::vector<std::vector<float>> floats(world);
    rethrow_first(run_world(world, [&, world = world, slow = slow](int r) {
      Options o = options(r, world, port, 10000, Algorithm::ring);
      o.slow_ranks = slow;
      o.slow_downlinks = down;  // results as whole segments from one rank
      o.segment_bytes = 64;
      CostModel tiny_latency{1e-9, 1e-6, 0};  // so segments stay small
      Communicator c(o, &tiny_latency);
      for (ReduceOp op : {ReduceOp::sum, ReduceOp::max, ReduceOp::min})
        for (size_t n : {size_t{0}, size_t{1}, static_cast<size_t>(world - 2), size_t{1000}, size_t{10'007}}) {
          std::vector<int32_t> data(n);
          for (size_t i = 0; i < n; ++i) data[i] = value<int32_t>(r, i);
          c.allreduce(data.data(), n, DataType::i32, op);
          for (size_t i = 0; i < n; ++i)
            ASSERT_EQ(data[i], reduce_ref<int32_t>(world, i, op)) << "world=" << world << " n=" << n << " down=" << down;
        }
      std::mt19937 gen(r);
      std::uniform_real_distribution<float> u(-1, 1);
      floats[r].resize(5000);
      for (float& x : floats[r]) x = u(gen);
      c.allreduce(floats[r].data(), floats[r].size(), DataType::f32, ReduceOp::sum);
    }));
    for (int r = 1; r < world; ++r) ASSERT_EQ(floats[r], floats[0]) << "world=" << world << " down=" << down;
  }
}

TEST(SlowRank, InvalidSetsAreRejected) {
  for (std::vector<int> bad : {std::vector<int>{3}, {-1}, {0, 0}, {0, 1, 2}}) {
    uint16_t port = free_port();
    auto errors = run_world(3, [&](int r) {
      Options o = options(r, 3, port);
      o.slow_ranks = bad;
      Communicator c(o);
    });
    for (auto& e : errors) EXPECT_TRUE(e) << "accepted a bad slow set";
  }
}

// fwd[r]: r's link to r+1, bwd[r]: r's link to r-1 (seconds, as measured
// by the receiver). Each link is as slow as its sender's uplink or its
// receiver's downlink, whichever is slower.
TEST(SlowRank, DetectionAttributesEachSlowLinkToTheRightRank) {
  auto links = [](int p, std::vector<double> up, std::vector<double> down) {
    std::vector<double> fwd(p), bwd(p);
    for (int r = 0; r < p; ++r) {
      fwd[r] = std::max(up[r], down[(r + 1) % p]);
      bwd[r] = std::max(up[r], down[(r + p - 1) % p]);
    }
    return std::make_pair(fwd, bwd);
  };
  std::vector<double> fast(8, 8.5);
  auto up3 = fast; up3[3] = 33;                       // slow sends
  auto [f1, b1] = links(8, up3, fast);
  EXPECT_EQ(find_slow_ranks(f1, b1), std::vector<int>{3});
  auto down5 = fast; down5[5] = 33;                   // slow receives: not its neighbours
  auto [f2, b2] = links(8, fast, down5);
  EXPECT_EQ(find_slow_ranks(f2, b2), std::vector<int>{5});
  auto up0 = fast; up0[0] = 17; auto down6 = fast; down6[6] = 30;  // two at once
  auto [f3, b3] = links(8, up0, down6);
  EXPECT_EQ(find_slow_ranks(f3, b3), (std::vector<int>{0, 6}));
  auto [f4, b4] = links(5, {8, 9, 7, 11, 8}, {8, 8, 9, 8, 7});  // jitter only
  EXPECT_TRUE(find_slow_ranks(f4, b4).empty());
  EXPECT_TRUE(find_slow_ranks({8, 30}, {8, 30}).empty());       // two ranks: nothing to route around

  // The model's beta comes from the links that avoid slow ranks.
  EXPECT_EQ(slowest_fast_link(f1, b1, {3}), 8.5);
  EXPECT_EQ(slowest_fast_link(f2, b2, {5}), 8.5);
  EXPECT_EQ(slowest_fast_link(f3, b3, {0, 6}), 8.5);
  EXPECT_EQ(slowest_fast_link({8, 9, 7}, {8, 8, 30}, {}), 30);  // nobody slow: the slowest link
  EXPECT_EQ(slowest_fast_link({30, 30, 30, 30}, {30, 30, 30, 30}, {0, 2}), 0);  // no fast ranks adjacent
}

// Re-measuring mid-run is a collective of its own: every rank must run it
// at the same call. Loopback timings are noise, so this also exercises
// whatever slow sets the noise produces.
TEST(SlowRank, RemeasuringMidRunKeepsRanksInStep) {
  uint16_t port = free_port();
  rethrow_first(run_world(4, [&](int r) {
    Options o = options(r, 4, port, 10000, Algorithm::ring);
    o.detect_slow_ranks = true;
    o.remeasure_every = 2;
    Communicator c(o);
    for (int call = 0; call < 7; ++call) {
      size_t n = 4000 + call * 1000;
      std::vector<int32_t> data(n);
      for (size_t i = 0; i < n; ++i) data[i] = value<int32_t>(r, i);
      c.allreduce(data.data(), n, DataType::i32, ReduceOp::sum);
      for (size_t i = 0; i < n; ++i) ASSERT_EQ(data[i], reduce_ref<int32_t>(4, i, ReduceOp::sum));
    }
  }));
}
