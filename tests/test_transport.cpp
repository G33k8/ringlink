#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <numeric>
#include <vector>

#include "test_util.hpp"

using namespace ringlink;
using namespace ringlink::test;

TEST(Transport, SingleRankNeedsNoNetwork) {
  Transport t(options(0, 1, free_port()));
  EXPECT_EQ(t.world(), 1);
  EXPECT_THROW(t.send(0, 1, nullptr, 0), Error);  // no self-sends
}

TEST(Transport, PairExchangesInBothDirectionsAtOnce) {
  // 8 MB each way exceeds socket buffers: a blocking send-then-recv
  // would deadlock here, sendrecv must not.
  const size_t n = 2'000'000;
  uint16_t port = free_port();
  rethrow_first(run_world(2, [&](int r) {
    Transport t(options(r, 2, port));
    std::vector<float> out(n, static_cast<float>(r + 1)), in(n, 0.f);
    int other = 1 - r;
    t.sendrecv(other, 7, out.data(), n * sizeof(float), other, 7, in.data(), n * sizeof(float));
    for (float v : in) ASSERT_EQ(v, static_cast<float>(other + 1));
  }));
}

TEST(Transport, RingShiftAcrossOddWorldAndSizes) {
  const int world = 5;
  uint16_t port = free_port();
  rethrow_first(run_world(world, [&](int r) {
    Transport t(options(r, world, port));
    int right = (r + 1) % world, left = (r + world - 1) % world;
    for (size_t n : {size_t{0}, size_t{1}, size_t{1000}, size_t{1} << 20}) {
      std::vector<uint32_t> out(n), in(n, 0);
      std::iota(out.begin(), out.end(), static_cast<uint32_t>(r * 1000));
      t.sendrecv(right, 3, out.data(), n * 4, left, 3, in.data(), n * 4);
      for (size_t i = 0; i < n; ++i) ASSERT_EQ(in[i], left * 1000 + i);
    }
  }));
}

TEST(Transport, FrameMismatchIsRejected) {
  uint16_t port = free_port();
  auto errors = run_world(2, [&](int r) {
    Transport t(options(r, 2, port, 2000));
    uint32_t x = 42;
    if (r == 0) t.send(1, /*tag=*/1, &x, sizeof x);
    else t.recv(0, /*tag=*/2, &x, sizeof x);  // wrong tag
  });
  EXPECT_FALSE(errors[0]);
  ASSERT_TRUE(errors[1]);
  EXPECT_THROW(std::rethrow_exception(errors[1]), Error);
}

TEST(Transport, LengthMismatchIsRejected) {
  uint16_t port = free_port();
  auto errors = run_world(2, [&](int r) {
    Transport t(options(r, 2, port, 2000));
    uint64_t big[4] = {};
    if (r == 0) t.send(1, 1, big, sizeof big);
    else t.recv(0, 1, big, 8);  // expects fewer bytes than were sent
  });
  ASSERT_TRUE(errors[1]);
}

TEST(Transport, SilentPeerTimesOut) {
  uint16_t port = free_port();
  auto start = std::chrono::steady_clock::now();
  auto errors = run_world(2, [&](int r) {
    Transport t(options(r, 2, port, 300));
    uint32_t x;
    if (r == 1) t.recv(0, 1, &x, sizeof x);
    // rank 0 stays connected but never sends, so only the deadline fires
    else std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  });
  auto elapsed = std::chrono::steady_clock::now() - start;
  ASSERT_TRUE(errors[1]);
  try {
    std::rethrow_exception(errors[1]);
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("timed out"), std::string::npos) << e.what();
  }
  EXPECT_LT(elapsed, std::chrono::seconds(3));
}

TEST(Transport, PeerExitIsReportedNotHung) {
  uint16_t port = free_port();
  auto errors = run_world(2, [&](int r) {
    Transport t(options(r, 2, port, 5000));
    uint32_t x;
    if (r == 1) t.recv(0, 1, &x, sizeof x);
    // rank 0 destroys its transport immediately, closing the socket
  });
  ASSERT_TRUE(errors[1]);
  try {
    std::rethrow_exception(errors[1]);
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("closed"), std::string::npos) << e.what();
  }
}

TEST(Transport, DifferentJobIsRefused) {
  uint16_t port = free_port();
  auto errors = run_world(2, [&](int r) {
    Options o = options(r, 2, port, 1000);
    o.job_id = static_cast<uint64_t>(r);  // the two ranks disagree
    Transport t(o);
  });
  EXPECT_TRUE(errors[0]);
}

TEST(Transport, LateJoinerUsesConnectTimeoutNotMessageTimeout) {
  // A short per-message deadline must not limit how long ranks may take to
  // start: containers and schedulers start ranks seconds apart.
  uint16_t port = free_port();
  rethrow_first(run_world(2, [&](int r) {
    Options o = options(r, 2, port, 200);
    o.connect_timeout = std::chrono::milliseconds(5000);
    if (r == 1) std::this_thread::sleep_for(std::chrono::milliseconds(800));
    Transport t(o);
    uint32_t x = 7;
    t.sendrecv(1 - r, 1, &x, 4, 1 - r, 1, &x, 4);
  }));
}

TEST(Transport, ResetOnAnUnrelatedConnectionDoesNotDefeatTheDeadline) {
  // Rank 2 exits holding unread data from rank 0, so its kernel resets that
  // connection. Rank 0 then waits on rank 1, which stays connected but
  // silent. The wait must time out after ~500 ms: a hangup on the unused
  // connection to rank 2 must neither spin the loop nor stop the deadline
  // from firing. (Found in review: it spun until rank 1 exited, ~4.8 s.)
  uint16_t port = free_port();
  std::atomic<bool> done{false};
  double waited_ms = -1;
  auto errors = run_world(3, [&](int r) {
    Transport t(options(r, 3, port, 500));
    if (r == 0) {
      std::vector<char> b(1000);
      t.send(2, 1, b.data(), b.size());
      std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let the reset arrive
      auto start = std::chrono::steady_clock::now();
      try {
        char x;
        t.recv(1, 1, &x, 1);
      } catch (...) {
        waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        done = true;
        throw;
      }
    } else if (r == 1) {
      for (int i = 0; i < 50 && !done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  });
  ASSERT_TRUE(errors[0]);
  EXPECT_LT(waited_ms, 1500);
}
