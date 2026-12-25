// Runs a world of ranks as threads in one process, over real TCP sockets.
#pragma once

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <exception>
#include <functional>
#include <thread>
#include <vector>

#include "ringlink/transport.hpp"

namespace ringlink::test {

inline uint16_t free_port() {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
  socklen_t len = sizeof a;
  getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
  close(fd);
  return ntohs(a.sin_port);
}

inline Options options(int rank, int world, uint16_t port, int timeout_ms = 10000,
                       Algorithm algo = Algorithm::automatic) {
  Options o;
  o.algorithm = algo;
  o.rank = rank;
  o.world = world;
  o.master_port = port;
  o.timeout = std::chrono::milliseconds(timeout_ms);
  o.connect_timeout = std::chrono::milliseconds(timeout_ms);
  return o;
}

// Calls fn(rank) on `world` threads; returns each rank's exception (or null).
inline std::vector<std::exception_ptr> run_world(int world, const std::function<void(int)>& fn) {
  std::vector<std::exception_ptr> errors(world);
  std::vector<std::thread> threads;
  for (int r = 0; r < world; ++r) {
    threads.emplace_back([&, r] {
      try {
        fn(r);
      } catch (...) {
        errors[r] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  return errors;
}

inline void rethrow_first(const std::vector<std::exception_ptr>& errors) {
  for (auto& e : errors) if (e) std::rethrow_exception(e);
}

}  // namespace ringlink::test
