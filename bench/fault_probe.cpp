// Runs all-reduces in a loop until a collective fails, then records when
// this rank noticed. scripts/fault.sh injects a fault into one rank and
// compares these times with the injection time.
//
// Writes results/fault_rank<r>.txt: "<unix_us> <error message>".
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "ringlink/comm.hpp"

using namespace ringlink;

int main() {
  Communicator c(Options::from_env());
  std::vector<float> data(1 << 18, 1.f);  // 1 MB: ring, ~10 ms per call at 1 Gbit/s
  long iterations = 0;
  try {
    for (;;) {
      c.allreduce(data.data(), data.size(), DataType::f32, ReduceOp::sum);
      std::fill(data.begin(), data.end(), 1.f);
      ++iterations;
    }
  } catch (const Error& e) {
    long long now = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
    std::string path = "results/fault_rank" + std::to_string(c.rank()) + ".txt";
    if (FILE* f = std::fopen(path.c_str(), "w")) {
      std::fprintf(f, "%lld %s\n", now, e.what());
      std::fclose(f);
    }
    std::printf("rank %d failed after %ld all-reduces: %s\n", c.rank(), iterations, e.what());
    return 1;
  }
}
