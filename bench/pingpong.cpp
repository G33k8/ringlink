// Point-to-point ping-pong between ranks 0 and 1: the ceiling every
// collective is measured against. Fits the alpha-beta model
//   time(n) = alpha + n * beta
// where alpha is per-message latency and 1/beta is link bandwidth.
//
// Usage: RANK=.. WORLD_SIZE=2 MASTER_ADDR=.. MASTER_PORT=.. ringlink_pingpong [max_bytes]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ringlink/transport.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  ringlink::Options opts = ringlink::Options::from_env();
  if (opts.world != 2) {
    std::fprintf(stderr, "pingpong needs WORLD_SIZE=2\n");
    return 2;
  }
  size_t max_bytes = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : (64u << 20);
  ringlink::Transport t(opts);
  int peer = 1 - t.rank();
  std::vector<char> buf(max_bytes);

  std::vector<double> xs, ys;
  if (t.rank() == 0) std::printf("%12s %8s %14s %12s\n", "bytes", "iters", "one_way_us", "GB/s");
  for (size_t n = 1; n <= max_bytes; n *= 4) {
    int iters = static_cast<int>(std::clamp<size_t>((256u << 20) / n, 5, 1000));
    std::vector<double> samples;
    for (int i = -3; i < iters; ++i) {  // 3 warm-up rounds
      auto start = Clock::now();
      if (t.rank() == 0) {
        t.send(peer, 0, buf.data(), n);
        t.recv(peer, 0, buf.data(), n);
      } else {
        t.recv(peer, 0, buf.data(), n);
        t.send(peer, 0, buf.data(), n);
      }
      double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 2;
      if (i >= 0) samples.push_back(us);
    }
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    double median = samples[samples.size() / 2];
    xs.push_back(static_cast<double>(n));
    ys.push_back(median);
    if (t.rank() == 0) std::printf("%12zu %8d %14.2f %12.4f\n", n, iters, median, n / median / 1e3);
  }

  if (t.rank() == 0) {
    // alpha from the smallest message (pure latency), beta from the slope to
    // the largest (pure bandwidth). A least-squares fit over all sizes would
    // be dominated by the big messages and could even give a negative alpha.
    double alpha = ys.front();
    double beta = (ys.back() - ys.front()) / (xs.back() - xs.front());
    std::printf("\nfit: alpha = %.2f us, beta = %.6f us/byte (%.3f GB/s)\n", alpha, beta, 1e-3 / beta);
  }
  return 0;
}
