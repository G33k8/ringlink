#include "ringlink/transport.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <thread>

namespace ringlink {
namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kMagic = 0x524c4e4b;  // "RLNK"
constexpr uint32_t kVersion = 1;

// Sent both ways when two ranks connect, and to the master at rendezvous.
struct Hello {
  uint32_t magic;
  uint32_t version;
  uint64_t job_id;
  int32_t rank;
  uint32_t port;  // the sender's listening port (rendezvous only)
};

// Prefixes every message. The receiver always knows how many bytes it
// expects, so `len` is checked against that, never used to allocate.
struct FrameHeader {
  uint32_t tag;
  uint32_t reserved;
  uint64_t len;
};

struct Endpoint {
  uint32_t ip;  // network byte order; 0 means "use master_addr"
  uint32_t port;
};

[[noreturn]] void fail(const std::string& what) { throw Error("ringlink: " + what); }
[[noreturn]] void fail_errno(const std::string& what) {
  fail(what + ": " + std::strerror(errno));
}

int ms_left(Clock::time_point deadline) {
  auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
  return static_cast<int>(std::clamp<int64_t>(left.count(), 0, INT_MAX));
}

void set_nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) fail_errno("fcntl");
}

void set_nodelay(int fd) {
  // Without this, Nagle's algorithm holds small frames back waiting for an
  // ACK, which adds tens of ms to every small collective.
  int one = 1;
  if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) < 0) fail_errno("TCP_NODELAY");
}

// Waits for `events` on fd until the deadline; throws on timeout.
void wait_fd(int fd, short events, Clock::time_point deadline, const char* what) {
  pollfd p{fd, events, 0};
  for (;;) {
    int n = poll(&p, 1, ms_left(deadline));
    if (n > 0) return;
    if (n == 0) fail(std::string("timed out during ") + what);
    if (errno != EINTR) fail_errno("poll");
  }
}

// Setup-time blocking I/O on a non-blocking socket, bounded by a deadline.
void io_all(int fd, void* buf, size_t len, bool writing, Clock::time_point deadline,
            const char* what) {
  auto* p = static_cast<char*>(buf);
  while (len > 0) {
    ssize_t n = writing ? ::send(fd, p, len, MSG_NOSIGNAL) : ::recv(fd, p, len, 0);
    if (n > 0) {
      p += n;
      len -= static_cast<size_t>(n);
    } else if (n == 0) {
      fail(std::string("peer closed connection during ") + what);
    } else if (errno == EAGAIN || errno == EINTR) {
      wait_fd(fd, writing ? POLLOUT : POLLIN, deadline, what);
    } else {
      fail_errno(what);
    }
  }
}

int make_listener(uint16_t port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) fail_errno("socket");
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons(port);
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0) {
    close(fd);
    fail_errno("bind port " + std::to_string(port));
  }
  try {
    if (listen(fd, 128) < 0) fail_errno("listen");
    set_nonblocking(fd);
  } catch (...) {
    close(fd);
    throw;
  }
  return fd;
}

uint16_t local_port(int fd) {
  sockaddr_in addr{};
  socklen_t len = sizeof addr;
  if (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0) fail_errno("getsockname");
  return ntohs(addr.sin_port);
}

int accept_one(int listen_fd, Clock::time_point deadline, uint32_t* peer_ip) {
  for (;;) {
    sockaddr_in addr{};
    socklen_t len = sizeof addr;
    int fd = accept4(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len, SOCK_NONBLOCK);
    if (fd >= 0) {
      if (peer_ip) *peer_ip = addr.sin_addr.s_addr;
      return fd;
    }
    if (errno != EAGAIN && errno != EINTR) fail_errno("accept");
    wait_fd(listen_fd, POLLIN, deadline, "accept");
  }
}

// Retrying connect() to a local ephemeral port that nobody listens on yet
// can make TCP connect a socket to itself (simultaneous open). Detect it.
bool connected_to_self(int fd) {
  sockaddr_in local{}, peer{};
  socklen_t a = sizeof local, b = sizeof peer;
  return getsockname(fd, reinterpret_cast<sockaddr*>(&local), &a) == 0 &&
         getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &b) == 0 &&
         local.sin_port == peer.sin_port && local.sin_addr.s_addr == peer.sin_addr.s_addr;
}

// Connects, retrying while the other side is not listening yet.
int connect_retry(const std::string& host, uint16_t port, Clock::time_point deadline) {
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  for (;;) {
    addrinfo* res = nullptr;
    int rc = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res);
    if (rc == 0) {
      int fd = socket(AF_INET, SOCK_STREAM, 0);
      int flags = fd < 0 ? -1 : fcntl(fd, F_GETFL, 0);
      if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        if (fd >= 0) close(fd);
        freeaddrinfo(res);
        fail_errno("socket");
      }
      int err = 0;
      if (connect(fd, res->ai_addr, res->ai_addrlen) < 0) {
        err = errno;
        if (err == EINPROGRESS) {
          pollfd p{fd, POLLOUT, 0};
          if (poll(&p, 1, std::min(ms_left(deadline), 1000)) == 1) {
            socklen_t len = sizeof err;
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
          } else {
            err = ETIMEDOUT;
          }
        }
      }
      freeaddrinfo(res);
      if (err == 0 && !connected_to_self(fd)) return fd;
      close(fd);
    }
    if (Clock::now() >= deadline) {
      fail("could not connect to " + host + ":" + std::to_string(port));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

void check_hello(const Hello& h, uint64_t job_id, int world) {
  if (h.magic != kMagic) fail("handshake: bad magic (not a ringlink peer?)");
  if (h.version != kVersion) {
    fail("handshake: protocol version " + std::to_string(h.version) + ", expected " +
         std::to_string(kVersion));
  }
  if (h.job_id != job_id) fail("handshake: peer belongs to a different job");
  if (h.rank < 0 || h.rank >= world) fail("handshake: rank " + std::to_string(h.rank) + " out of range");
}

std::string ip_string(uint32_t ip) {
  char buf[INET_ADDRSTRLEN];
  in_addr a{ip};
  inet_ntop(AF_INET, &a, buf, sizeof buf);
  return buf;
}

long env_long(const char* name, long fallback) {
  const char* v = std::getenv(name);
  return v ? std::strtol(v, nullptr, 10) : fallback;
}

}  // namespace

Options Options::from_env() {
  Options o;
  o.rank = static_cast<int>(env_long("RANK", 0));
  o.world = static_cast<int>(env_long("WORLD_SIZE", 1));
  if (const char* a = std::getenv("MASTER_ADDR")) o.master_addr = a;
  o.master_port = static_cast<uint16_t>(env_long("MASTER_PORT", 29500));
  o.job_id = static_cast<uint64_t>(env_long("RINGLINK_JOB_ID", 0));
  o.timeout = std::chrono::milliseconds(env_long("RINGLINK_TIMEOUT_MS", 30000));
  o.connect_timeout = std::chrono::milliseconds(env_long("RINGLINK_CONNECT_TIMEOUT_MS", 60000));
  if (o.timeout.count() <= 0 || o.connect_timeout.count() <= 0) fail("timeouts must be positive");
  if (const char* a = std::getenv("RINGLINK_ALGO")) {
    std::string algo = a;
    if (algo == "ring") o.algorithm = Algorithm::ring;
    else if (algo == "rd") o.algorithm = Algorithm::recursive_doubling;
    else if (algo != "auto") fail("RINGLINK_ALGO must be auto, ring or rd, not " + algo);
  }
  long segment = env_long("RINGLINK_SEGMENT_BYTES", static_cast<long>(o.segment_bytes));
  if (segment <= 0) fail("RINGLINK_SEGMENT_BYTES must be positive");
  o.segment_bytes = static_cast<size_t>(segment);
  if (const char* t = std::getenv("RINGLINK_TRACE")) o.trace_path = t;
  if (const char* d = std::getenv("RINGLINK_DETERMINISTIC")) o.deterministic = std::string(d) == "1";
  if (const char* e = std::getenv("RINGLINK_EF")) o.error_feedback = std::string(e) != "0";
  if (const char* c = std::getenv("RINGLINK_COMPRESS")) {
    std::string mode = c;
    if (mode == "bf16") o.compress_bf16 = true;
    else if (mode == "int8") o.compress_int8 = true;
    else if (mode != "none") fail("RINGLINK_COMPRESS must be bf16, int8 or none, not " + mode);
  }
  return o;
}

Transport::Transport(const Options& opts)
    : rank_(opts.rank), world_(opts.world), timeout_(opts.timeout), connect_timeout_(opts.connect_timeout) {
  if (world_ < 1 || rank_ < 0 || rank_ >= world_) {
    fail("invalid rank " + std::to_string(rank_) + " for world " + std::to_string(world_));
  }
  fds_.assign(world_, -1);
  try {
    if (world_ > 1) connect_mesh(opts);
  } catch (...) {
    for (int fd : fds_) if (fd >= 0) close(fd);
    throw;
  }
}

Transport::~Transport() {
  for (int fd : fds_) if (fd >= 0) close(fd);
}

// Rendezvous then mesh. Every rank opens a listener on an ephemeral port and
// reports it to rank 0, which hands back the full address table. Then each
// rank connects to every lower rank and accepts every higher one; both
// sides exchange a Hello so a stray or mismatched process is refused.
void Transport::connect_mesh(const Options& opts) {
  auto deadline = Clock::now() + connect_timeout_;
  int listener = make_listener(0);
  Hello me{kMagic, kVersion, opts.job_id, rank_, local_port(listener)};
  std::vector<Endpoint> table(world_);

  try {
    if (rank_ == 0) {
      int master = make_listener(opts.master_port);
      std::vector<int> clients;
      try {
        table[0] = {0, me.port};
        std::vector<bool> seen(world_, false);
        seen[0] = true;
        for (int i = 1; i < world_; ++i) {
          uint32_t ip = 0;
          int c = accept_one(master, deadline, &ip);
          clients.push_back(c);
          Hello h{};
          io_all(c, &h, sizeof h, false, deadline, "rendezvous");
          check_hello(h, opts.job_id, world_);
          if (seen[h.rank]) fail("rendezvous: rank " + std::to_string(h.rank) + " joined twice");
          seen[h.rank] = true;
          table[h.rank] = {ip, h.port};
        }
        for (int c : clients) io_all(c, table.data(), table.size() * sizeof(Endpoint), true, deadline, "rendezvous");
      } catch (...) {
        for (int c : clients) close(c);
        close(master);
        throw;
      }
      for (int c : clients) close(c);
      close(master);
    } else {
      int m = connect_retry(opts.master_addr, opts.master_port, deadline);
      try {
        io_all(m, &me, sizeof me, true, deadline, "rendezvous");
        io_all(m, table.data(), table.size() * sizeof(Endpoint), false, deadline, "rendezvous");
      } catch (...) {
        close(m);
        throw;
      }
      close(m);
    }

    for (int peer = 0; peer < rank_; ++peer) {
      std::string host = table[peer].ip ? ip_string(table[peer].ip) : opts.master_addr;
      int fd = connect_retry(host, static_cast<uint16_t>(table[peer].port), deadline);
      fds_[peer] = fd;
      io_all(fd, &me, sizeof me, true, deadline, "handshake");
      Hello h{};
      io_all(fd, &h, sizeof h, false, deadline, "handshake");
      check_hello(h, opts.job_id, world_);
      if (h.rank != peer) fail("handshake: expected rank " + std::to_string(peer));
    }
    for (int i = rank_ + 1; i < world_; ++i) {
      int fd = accept_one(listener, deadline, nullptr);
      Hello h{};
      try {
        io_all(fd, &h, sizeof h, false, deadline, "handshake");
        check_hello(h, opts.job_id, world_);
        if (h.rank <= rank_ || fds_[h.rank] >= 0) fail("handshake: unexpected rank " + std::to_string(h.rank));
      } catch (...) {
        close(fd);
        throw;
      }
      fds_[h.rank] = fd;
      io_all(fd, &me, sizeof me, true, deadline, "handshake");
    }
  } catch (...) {
    close(listener);
    throw;
  }
  close(listener);

  for (int fd : fds_) {
    if (fd >= 0) set_nodelay(fd);
  }
}

void Transport::abort() {
  for (int fd : fds_) {
    if (fd >= 0) shutdown(fd, SHUT_RDWR);
  }
}

void Transport::send(int peer, uint32_t tag, const void* buf, size_t len) {
  sendrecv(peer, tag, buf, len, -1, 0, nullptr, 0);
}

void Transport::recv(int peer, uint32_t tag, void* buf, size_t len) {
  sendrecv(-1, 0, nullptr, 0, peer, tag, buf, len);
}

void Transport::sendrecv(int to, uint32_t stag, const void* sbuf, size_t slen,
                         int from, uint32_t rtag, void* rbuf, size_t rlen) {
  auto check_peer = [&](int p) {
    if (p < 0 || p >= world_ || p == rank_) fail("invalid peer " + std::to_string(p));
  };
  bool sending = to != -1, receiving = from != -1;
  if (sending) check_peer(to);
  if (receiving) check_peer(from);

  FrameHeader shdr{stag, 0, slen};
  size_t sent = 0, send_total = sizeof shdr + slen;
  FrameHeader rhdr{};
  size_t got = 0, recv_total = sizeof rhdr + rlen;
  auto deadline = Clock::now() + timeout_;

  {
    while (sending || receiving) {
      bool progressed = false;

      if (sending) {
        // One gather-write covers header and payload, so a small message
        // is a single syscall and a single TCP segment.
        iovec iov[2];
        int cnt = 0;
        if (sent < sizeof shdr) {
          iov[cnt++] = {reinterpret_cast<char*>(&shdr) + sent, sizeof shdr - sent};
          if (slen) iov[cnt++] = {const_cast<void*>(sbuf), slen};
        } else {
          size_t off = sent - sizeof shdr;
          iov[cnt++] = {const_cast<char*>(static_cast<const char*>(sbuf)) + off, slen - off};
        }
        msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = static_cast<size_t>(cnt);
        ssize_t n = sendmsg(fds_[to], &msg, MSG_NOSIGNAL);
        if (n > 0) {
          sent += static_cast<size_t>(n);
          progressed = true;
          if (sent == send_total) sending = false;
        } else if (errno != EAGAIN && errno != EINTR) {
          fail_errno("send to rank " + std::to_string(to));
        }
      }

      if (receiving) {
        // Read the header alone first and validate it before any payload
        // byte lands in the caller's buffer; then read straight into it.
        char* dst;
        size_t want;
        if (got < sizeof rhdr) {
          dst = reinterpret_cast<char*>(&rhdr) + got;
          want = sizeof rhdr - got;
        } else {
          dst = static_cast<char*>(rbuf) + (got - sizeof rhdr);
          want = recv_total - got;
        }
        ssize_t n = ::recv(fds_[from], dst, want, 0);
        if (n > 0) {
          got += static_cast<size_t>(n);
          progressed = true;
          if (got == sizeof rhdr && (rhdr.tag != rtag || rhdr.len != rlen)) {
            throw MismatchError(
                "ringlink: frame mismatch from rank " + std::to_string(from) + ": got tag " +
                    std::to_string(rhdr.tag) + " len " + std::to_string(rhdr.len) +
                    ", expected tag " + std::to_string(rtag) + " len " + std::to_string(rlen),
                from, rhdr.tag, rhdr.len, rtag, rlen);
          }
          if (got == recv_total) receiving = false;
        } else if (n == 0) {
          fail("rank " + std::to_string(from) + " closed the connection (it exited or aborted after a failure)");
        } else if (errno != EAGAIN && errno != EINTR) {
          fail_errno("recv from rank " + std::to_string(from));
        }
      }

      if (progressed || !(sending || receiving)) continue;

      // Nothing moved: sleep until one of *this call's* sockets is ready.
      // Only those sockets are watched, so a hangup on some other peer's
      // connection cannot wake this loop. (The first version kept every
      // peer in one epoll set; level-triggered epoll reports hangups even
      // on sockets with no interest set, and a reset connection to an
      // uninvolved rank made this loop spin and never reach its deadline.)
      pollfd pfds[2];
      nfds_t n = 0;
      if (to != -1 && to == from) {
        pfds[n++] = {fds_[to], static_cast<short>((sending ? POLLOUT : 0) | (receiving ? POLLIN : 0)), 0};
      } else {
        if (sending) pfds[n++] = {fds_[to], POLLOUT, 0};
        if (receiving) pfds[n++] = {fds_[from], POLLIN, 0};
      }
      int ready = poll(pfds, n, ms_left(deadline));
      if (ready < 0 && errno != EINTR) fail_errno("poll");
      if (ready == 0 || Clock::now() >= deadline) {
        fail("timed out after " + std::to_string(timeout_.count()) + " ms (send to " +
             std::to_string(to) + ", recv from " + std::to_string(from) + ")");
      }
      // Hangup/error events fall through: the next send/recv reports them.
    }
  }
}

}  // namespace ringlink
