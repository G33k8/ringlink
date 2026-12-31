// Collective benchmark in the nccl-tests convention.
//   algbw = bytes / time
//   busbw = algbw * factor, where factor is the fraction of the data each
//           rank must move over its link: 2(p-1)/p for allreduce,
//           (p-1)/p for allgather and reduce_scatter, 1 for broadcast.
// busbw is comparable to the link's bandwidth for every op and world size,
// so "busbw / link rate" is the percentage of the theoretical limit.
//
// Each iteration's time is the slowest rank's (a collective is done when
// its last rank is), reported as median with p5/p95 spread.
//
// Usage: ringlink_collective [op] [max_bytes] [csv_path]
//   op: allreduce (default) | allgather | reduce_scatter | alltoall | broadcast
//       | timeline: ITERS (default 60) all-reduces of max_bytes, one line
//         each with its time and the slow ranks in use (to watch
//         re-measurement follow a link that changes mid-run)
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "ringlink/comm.hpp"

using namespace ringlink;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  std::string op = argc > 1 ? argv[1] : "allreduce";
  size_t max_bytes = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : (64u << 20);
  FILE* csv = argc > 3 ? std::fopen(argv[3], "w") : nullptr;

  Communicator c(Options::from_env());
  int p = c.world();
  double factor = op == "allreduce" ? 2.0 * (p - 1) / p
                  : op == "broadcast" ? 1.0
                                      : static_cast<double>(p - 1) / p;
  std::vector<float> buf(max_bytes / 4), out(max_bytes / 4);

  if (c.rank() == 0) {
    const CostModel& m = c.model();
    std::string slow;
    for (int s : c.slow_ranks()) slow += (slow.empty() ? "" : ",") + std::to_string(s);
    std::printf("# %s, %d ranks; model alpha=%.1fus beta=%.3fns/B gamma=%.3fns/B; slow ranks [%s] beta=%.3fns/B\n", op.c_str(), p,
                m.alpha * 1e6, m.beta * 1e9, m.gamma * 1e9, slow.c_str(), c.slow_beta() * 1e9);
    std::printf("%12s %10s %10s %10s %10s %10s %10s %6s %12s %10s\n", "bytes", "median_us", "p5_us", "p95_us",
                "p99_us", "algbw_GBs", "busbw_GBs", "algo", "predicted_us", "mean_us");
    if (csv) std::fprintf(csv, "op,ranks,bytes,median_us,p5_us,p95_us,algbw_GBs,busbw_GBs,algo,predicted_us\n");
  }

  if (op == "timeline") {
    std::vector<float> data(max_bytes / 4);
    int iters = static_cast<int>(std::strtol(std::getenv("ITERS") ? std::getenv("ITERS") : "60", nullptr, 10));
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
      c.barrier();
      auto start = Clock::now();
      c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
      double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      if (c.rank() == 0) {
        std::string slow;
        for (int s : c.slow_ranks()) slow += (slow.empty() ? "" : ",") + std::to_string(s);
        std::printf("t=%6.1fs call %3d %8.1f ms slow [%s]\n",
                    std::chrono::duration<double>(start - t0).count(), i, ms, slow.c_str());
        std::fflush(stdout);
      }
    }
    return 0;
  }

  for (size_t nominal = 1024; nominal <= max_bytes; nominal *= 4) {
    size_t count = nominal / 4;
    // For allgather / reduce_scatter each rank contributes a slice of
    // count / p; report what actually moved when p does not divide count.
    size_t slice = count / static_cast<size_t>(p);
    size_t bytes = op == "allreduce" || op == "broadcast" ? nominal : slice * p * 4;
    int iters = static_cast<int>(std::clamp<size_t>((512u << 20) / bytes, 5, 200));
    std::vector<double> times;
    for (int i = -2; i < iters; ++i) {
      c.barrier();
      auto start = Clock::now();
      if (op == "allreduce") c.allreduce(buf.data(), count, DataType::f32, ReduceOp::sum);
      else if (op == "allgather") c.allgather(buf.data(), out.data(), slice, DataType::f32);
      else if (op == "reduce_scatter") c.reduce_scatter(buf.data(), out.data(), slice, DataType::f32, ReduceOp::sum);
      else if (op == "broadcast") c.broadcast(buf.data(), count, DataType::f32, 0);
      else if (op == "alltoall") c.alltoall(buf.data(), out.data(), slice, DataType::f32);
      else { std::fprintf(stderr, "unknown op %s\n", op.c_str()); return 2; }
      if (i >= 0) times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
    }
    c.allreduce(times.data(), times.size(), DataType::f64, ReduceOp::max);
    std::sort(times.begin(), times.end());
    auto pct = [&](double q) { return times[static_cast<size_t>(q * (times.size() - 1))]; };
    double med = pct(0.5), algbw = bytes / med / 1e3, busbw = algbw * factor;
    if (c.rank() == 0) {
      // The algorithm and prediction columns describe all-reduce only;
      // other collectives choose their variant internally ("auto").
      bool ar = op == "allreduce";
      Algorithm a = ar ? c.choose(bytes) : Algorithm::automatic;
      double pred = a == Algorithm::ring ? c.model().ring(bytes, p) * 1e6
                    : a == Algorithm::recursive_doubling ? c.model().recursive_doubling(bytes, p) * 1e6 : 0;
      std::printf("%12zu %10.1f %10.1f %10.1f %10.1f %10.4f %10.4f %6s %12.1f %10.1f\n", bytes, med, pct(0.05),
                  pct(0.95), pct(0.99), algbw, busbw, to_string(a), pred,
                  std::accumulate(times.begin(), times.end(), 0.0) / times.size());
      if (csv) {
        std::fprintf(csv, "%s,%d,%zu,%.1f,%.1f,%.1f,%.5f,%.5f,%s,%.1f\n", op.c_str(), p, bytes, med,
                     pct(0.05), pct(0.95), algbw, busbw, to_string(a), pred);
      }
    }
  }
  if (csv) std::fclose(csv);
  // Where the CPU went: user = ringlink + reduction, sys = kernel TCP/IP.
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  if (c.rank() == 0) {
    std::printf("cpu: user %.2f s, sys %.2f s\n", ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6,
                ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6);
  }
  return 0;
}
