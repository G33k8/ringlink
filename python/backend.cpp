// ringlink as a torch.distributed backend.
//
// DDP needs four collectives from a CPU backend: allreduce (every gradient
// bucket, every step), broadcast (parameters at start-up, buffers before
// each forward), allgather (shape checks at start-up) and barrier. All of
// them return a Work whose future DDP chains on, so they must run
// asynchronously: each call is queued to a progress thread that owns a
// Communicator, and returns at once. DDP keeps computing gradients for the
// next bucket while earlier buckets are on the wire.
//
// Streams: RINGLINK_STREAMS (default 2) independent Communicators, each
// with its own TCP mesh and progress thread, so two buckets can be on the
// wire at once and the kernel's TCP work spreads over two cores. All-reduce
// k goes to stream k mod n: every rank issues the same calls in the same
// order, so every rank makes the same assignment (a choice based on memory
// addresses or timing would differ between ranks and deadlock). Other
// collectives use stream 0. To keep PyTorch's in-order semantics, an
// operation whose tensor overlaps one still in flight waits for it first,
// and a barrier waits for everything in flight.
//
// RINGLINK_ORDER=negotiate (for comm hooks such as PowerSGD with several
// buckets): collectives issued from completion callbacks reach each rank
// in a different order, because each rank's data arrives at a different
// time. Each collective gets a logical id that is the same on every rank:
// collectives the program issues are numbered in program order, and one
// issued from inside a callback is named after the collective whose
// completion ran that callback ("child 0 of #12"). One executor thread
// repeatedly swaps its ready ids with every rank over a separate control
// mesh and runs the smallest id that every rank has ready, so all ranks
// run the same collectives in the same order. Cost: one small all-gather
// per collective, and no stream parallelism.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <thread>

#include "ringlink/comm.hpp"

namespace {

using ringlink::DataType;
using ringlink::ReduceOp;

DataType to_dtype(const at::Tensor& t) {
  switch (t.scalar_type()) {
    case at::kFloat: return DataType::f32;
    case at::kDouble: return DataType::f64;
    case at::kInt: return DataType::i32;
    case at::kLong: return DataType::i64;
    default: TORCH_CHECK(false, "ringlink: unsupported dtype ", t.scalar_type());
  }
}

ReduceOp to_op(const c10d::ReduceOp& op) {
  if (op == c10d::ReduceOp::SUM) return ReduceOp::sum;
  if (op == c10d::ReduceOp::MAX) return ReduceOp::max;
  if (op == c10d::ReduceOp::MIN) return ReduceOp::min;
  TORCH_CHECK(false, "ringlink: unsupported reduce op");
}

void check_tensor(const at::Tensor& t) {
  TORCH_CHECK(t.device().is_cpu(), "ringlink: only CPU tensors are supported");
  TORCH_CHECK(!t.is_sparse(), "ringlink: sparse tensors are not supported");
}

void check_single(const std::vector<at::Tensor>& ts) {
  TORCH_CHECK(ts.size() == 1, "ringlink: expects exactly one tensor per call, got ", ts.size());
  check_tensor(ts[0]);
}

// Completed through its future; DDP's reducer calls getFuture() on every
// bucket, which the base class does not implement.
class RinglinkWork : public c10d::Work {
 public:
  RinglinkWork(c10d::OpType op, std::vector<at::Tensor> outputs)
      : Work(-1, op),
        outputs_(std::move(outputs)),
        future_(c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()))) {}

  bool isCompleted() override { return future_->completed(); }
  bool isSuccess() const override { return future_->completed() && !future_->hasError(); }
  std::exception_ptr exception() const override {
    return future_->hasError() ? future_->exception_ptr() : nullptr;
  }
  bool wait(std::chrono::milliseconds /*timeout*/) override {
    future_->wait();
    if (future_->hasError()) std::rethrow_exception(future_->exception_ptr());
    return true;
  }
  std::vector<at::Tensor> result() override { return outputs_; }
  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override { return future_; }

  void succeed() { future_->markCompleted(c10::IValue(outputs_)); }
  void fail(std::exception_ptr e) { future_->setError(e); }

  // Logical id (negotiate mode): a path such as {12, 1, 0, 0} = child 0 of
  // #12. Entries are 1-based, 0 ends the path, so a parent sorts first.
  std::array<uint32_t, 4> key{};
  std::atomic<uint32_t> children{0};

 private:
  std::vector<at::Tensor> outputs_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
};

// The collective whose completion is running callbacks on this thread.
thread_local RinglinkWork* completing = nullptr;

class ProcessGroupRinglink : public c10d::Backend {
 public:
  ProcessGroupRinglink(const c10::intrusive_ptr<c10d::Store>& store, int rank, int size,
                       std::chrono::milliseconds timeout)
      : Backend(rank, size) {
    const char* n = std::getenv("RINGLINK_STREAMS");
    int nstreams = n ? std::max(1, std::atoi(n)) : 2;
    // RINGLINK_SYNC=1 runs every collective in the calling thread: the
    // baseline for measuring how much the async progress threads overlap.
    const char* sync = std::getenv("RINGLINK_SYNC");
    sync_ = sync && std::string(sync) == "1";
    if (sync_) nstreams = 1;
    const char* order = std::getenv("RINGLINK_ORDER");
    negotiate_ = order && std::string(order) == "negotiate";
    TORCH_CHECK(!(negotiate_ && sync_), "ringlink: RINGLINK_ORDER=negotiate needs async mode");
    if (negotiate_) nstreams = 2;  // stream 0: data, stream 1: control

    for (int i = 0; i < nstreams; ++i) {
      // torchrun's TCPStore already owns MASTER_PORT, so rank 0 picks a
      // free port per stream for ringlink's own rendezvous and publishes it
      // through the store with its own host name (MASTER_ADDR is the store's
      // host, which in a subgroup or with tcp:// / file:// init need not be
      // this group's rank 0) and a random job id so meshes never cross.
      // RINGLINK_HOST overrides the published name, e.g. with an IP.
      ringlink::Options o = ringlink::Options::from_env();
      o.rank = rank;
      o.world = size;
      // PyTorch's default process-group timeout is 30 minutes: a frozen
      // rank would stall the job that long. RINGLINK_TIMEOUT_MS overrides it.
      if (!std::getenv("RINGLINK_TIMEOUT_MS")) o.timeout = timeout;
      std::string key = "ringlink_rendezvous_" + std::to_string(i);
      if (rank == 0) {
        std::random_device rd;
        uint64_t job = (static_cast<uint64_t>(rd()) << 32) | rd();
        std::string value = own_host() + " " + std::to_string(free_port()) + " " + std::to_string(job);
        store->set(key, std::vector<uint8_t>(value.begin(), value.end()));
      }
      auto bytes = store->get(key);
      std::istringstream in(std::string(bytes.begin(), bytes.end()));
      int port = 0;
      in >> o.master_addr >> port >> o.job_id;
      TORCH_CHECK(in && port > 0 && port < 65536, "ringlink: malformed rendezvous record in store");
      o.master_port = static_cast<uint16_t>(port);
      auto st = std::make_unique<Stream>();
      st->comm = std::make_unique<ringlink::Communicator>(o);
      streams_.push_back(std::move(st));
    }
    if (negotiate_) {
      executor_ = std::thread([this] { negotiate_loop(); });
    } else if (!sync_) {
      for (auto& st : streams_) {
        Stream* raw = st.get();
        raw->worker = std::thread([raw] { raw->loop(); });
      }
    }
  }

  ~ProcessGroupRinglink() override {
    for (auto& st : streams_) {
      {
        std::lock_guard<std::mutex> lock(st->mu);
        st->stop = true;
      }
      st->cv.notify_all();
    }
    for (auto& st : streams_) {
      if (st->worker.joinable()) st->worker.join();
    }
    {
      std::lock_guard<std::mutex> lock(ready_mu_);
      stop_ = true;
    }
    ready_cv_.notify_all();
    if (executor_.joinable()) executor_.join();
  }

  const std::string getBackendName() const override { return "ringlink"; }

  c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor>& tensors,
                                           const c10d::AllreduceOptions& opts) override {
    check_single(tensors);
    at::Tensor t = tensors[0];
    DataType dt = to_dtype(t);
    ReduceOp op = to_op(opts.reduceOp);
    size_t s = negotiate_ ? 0 : next_allreduce_++ % streams_.size();
    ringlink::Communicator* c = streams_[s]->comm.get();
    return enqueue(c10d::OpType::ALLREDUCE, {t}, s, {t}, false, [c, t, dt, op] {
      at::Tensor ct = t.contiguous();
      c->allreduce(ct.data_ptr(), ct.numel(), dt, op);
      if (!ct.is_same(t)) t.copy_(ct);
    });
  }

  c10::intrusive_ptr<c10d::Work> broadcast(std::vector<at::Tensor>& tensors,
                                           const c10d::BroadcastOptions& opts) override {
    check_single(tensors);
    at::Tensor t = tensors[0];
    DataType dt = to_dtype(t);
    int root = static_cast<int>(opts.rootRank);
    ringlink::Communicator* c = streams_[0]->comm.get();
    return enqueue(c10d::OpType::BROADCAST, {t}, 0, {t}, false, [c, t, dt, root] {
      at::Tensor ct = t.contiguous();
      c->broadcast(ct.data_ptr(), ct.numel(), dt, root);
      if (!ct.is_same(t)) t.copy_(ct);
    });
  }

  c10::intrusive_ptr<c10d::Work> allgather(std::vector<std::vector<at::Tensor>>& outputs,
                                           std::vector<at::Tensor>& inputs,
                                           const c10d::AllgatherOptions& /*opts*/) override {
    check_single(inputs);
    TORCH_CHECK(outputs.size() == 1 && static_cast<int>(outputs[0].size()) == size_,
                "ringlink: allgather needs one output list of world-size tensors");
    at::Tensor in = inputs[0];
    std::vector<at::Tensor> outs = outputs[0];
    for (auto& o : outs) {
      check_tensor(o);
      TORCH_CHECK(o.numel() == in.numel() && o.scalar_type() == in.scalar_type(),
                  "ringlink: allgather outputs must match the input");
    }
    DataType dt = to_dtype(in);
    std::vector<at::Tensor> touched = outs;
    touched.push_back(in);
    ringlink::Communicator* c = streams_[0]->comm.get();
    int world = size_;
    return enqueue(c10d::OpType::ALLGATHER, outs, 0, touched, false, [c, in, outs, dt, world] {
      at::Tensor ci = in.contiguous();
      at::Tensor flat = at::empty({static_cast<int64_t>(world) * ci.numel()}, ci.options());
      c->allgather(ci.data_ptr(), flat.data_ptr(), ci.numel(), dt);
      for (int r = 0; r < world; ++r) outs[r].copy_(flat.narrow(0, r * ci.numel(), ci.numel()).view_as(outs[r]));
    });
  }

  // FSDP gathers flat parameters with all_gather_into_tensor (= this).
  c10::intrusive_ptr<c10d::Work> _allgather_base(at::Tensor& output, at::Tensor& input,
                                                 const c10d::AllgatherOptions& /*opts*/) override {
    check_tensor(input);
    check_tensor(output);
    TORCH_CHECK(output.numel() == input.numel() * size_ && output.scalar_type() == input.scalar_type(),
                "ringlink: output must hold world-size copies of the input");
    TORCH_CHECK(output.is_contiguous(), "ringlink: output must be contiguous");
    at::Tensor in = input, out = output;
    DataType dt = to_dtype(in);
    ringlink::Communicator* c = streams_[0]->comm.get();
    return enqueue(c10d::OpType::_ALLGATHER_BASE, {out}, 0, {in, out}, false, [c, in, out, dt] {
      at::Tensor ci = in.contiguous();
      c->allgather(ci.data_ptr(), out.data_ptr(), ci.numel(), dt);
    });
  }

  // FSDP reduce-scatters gradients with reduce_scatter_tensor (= this).
  c10::intrusive_ptr<c10d::Work> _reduce_scatter_base(at::Tensor& output, at::Tensor& input,
                                                      const c10d::ReduceScatterOptions& opts) override {
    check_tensor(input);
    check_tensor(output);
    TORCH_CHECK(input.numel() == output.numel() * size_ && output.scalar_type() == input.scalar_type(),
                "ringlink: input must hold world-size slices of the output");
    TORCH_CHECK(output.is_contiguous(), "ringlink: output must be contiguous");
    at::Tensor in = input, out = output;
    DataType dt = to_dtype(in);
    ReduceOp op = to_op(opts.reduceOp);
    ringlink::Communicator* c = streams_[0]->comm.get();
    return enqueue(c10d::OpType::_REDUCE_SCATTER_BASE, {out}, 0, {in, out}, false, [c, in, out, dt, op] {
      at::Tensor ci = in.contiguous();
      c->reduce_scatter(ci.data_ptr(), out.data_ptr(), out.numel(), dt, op);
    });
  }

  // all_to_all_single with equal splits (mixture-of-experts dispatch).
  c10::intrusive_ptr<c10d::Work> alltoall_base(at::Tensor& output, at::Tensor& input,
                                               std::vector<int64_t>& output_splits,
                                               std::vector<int64_t>& input_splits,
                                               const c10d::AllToAllOptions& /*opts*/) override {
    check_tensor(input);
    check_tensor(output);
    TORCH_CHECK(output_splits.empty() && input_splits.empty(),
                "ringlink: all_to_all_single supports equal splits only");
    TORCH_CHECK(input.numel() == output.numel() && input.numel() % size_ == 0 &&
                    output.scalar_type() == input.scalar_type() && output.is_contiguous(),
                "ringlink: all_to_all_single needs equal, contiguous input and output divisible by world size");
    at::Tensor in = input, out = output;
    DataType dt = to_dtype(in);
    int world = size_;
    ringlink::Communicator* c = streams_[0]->comm.get();
    return enqueue(c10d::OpType::ALLTOALL_BASE, {out}, 0, {in, out}, false, [c, in, out, dt, world] {
      at::Tensor ci = in.contiguous();
      c->alltoall(ci.data_ptr(), out.data_ptr(), ci.numel() / world, dt);
    });
  }

  c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions& /*opts*/) override {
    ringlink::Communicator* c = streams_[0]->comm.get();
    return enqueue(c10d::OpType::BARRIER, {}, 0, {}, true, [c] { c->barrier(); });
  }

 private:
  struct Stream {
    std::unique_ptr<ringlink::Communicator> comm;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> queue;
    bool stop = false;

    // Runs tasks strictly in enqueue order.
    void loop() {
      for (;;) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(mu);
          cv.wait(lock, [this] { return stop || !queue.empty(); });
          if (queue.empty()) return;  // stop and drained
          task = std::move(queue.front());
          queue.pop_front();
        }
        task();
      }
    }
  };

  // A collective that has been enqueued and not finished: the storage
  // ranges it reads or writes.
  struct InFlight {
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    bool everything;  // a barrier: ordered after and before everything
    c10::intrusive_ptr<RinglinkWork> work;
  };

  static std::pair<uintptr_t, uintptr_t> range_of(const at::Tensor& t) {
    auto begin = reinterpret_cast<uintptr_t>(t.storage().data());
    return {begin, begin + t.storage().nbytes()};
  }

  static bool overlaps(const InFlight& a, const InFlight& b) {
    if (a.everything || b.everything) return true;
    for (auto& x : a.ranges)
      for (auto& y : b.ranges)
        if (x.first < y.second && y.first < x.second) return true;
    return false;
  }

  static std::string own_host() {
    if (const char* h = std::getenv("RINGLINK_HOST")) return h;
    char name[256] = {};
    TORCH_CHECK(gethostname(name, sizeof name - 1) == 0, "ringlink: gethostname failed");
    return name;
  }

  static uint16_t free_port() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
    socklen_t len = sizeof a;
    getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
    close(fd);
    return ntohs(a.sin_port);
  }

  c10::intrusive_ptr<c10d::Work> enqueue(c10d::OpType op, std::vector<at::Tensor> outputs, size_t stream,
                                         const std::vector<at::Tensor>& touched, bool everything,
                                         std::function<void()> fn) {
    auto work = c10::make_intrusive<RinglinkWork>(op, std::move(outputs));
    if (negotiate_) return enqueue_ordered(work, std::move(fn));
    InFlight entry{{}, everything, work};
    for (auto& t : touched) entry.ranges.push_back(range_of(t));

    // Earlier in-flight operations this one must follow.
    std::vector<c10::intrusive_ptr<RinglinkWork>> deps;
    std::list<InFlight>::iterator self;
    {
      std::lock_guard<std::mutex> lock(inflight_mu_);
      for (auto& other : inflight_)
        if (overlaps(entry, other)) deps.push_back(other.work);
      self = inflight_.insert(inflight_.end(), std::move(entry));
    }

    auto task = [this, work, deps, self, fn = std::move(fn)] {
      for (auto& d : deps) d->getFuture()->wait();  // earlier ops only: no cycles
      std::exception_ptr error;
      try {
        fn();
      } catch (...) {
        error = std::current_exception();
      }
      // Leave the in-flight list before completing, so a caller woken by
      // the future never waits on this op again.
      forget(self);
      // Completing a future runs its .then() callbacks in the completing
      // thread, and PowerSGD's callbacks wait on new all-reduces. Run on a
      // progress thread, such a callback would wait on work queued behind
      // itself, forever. So completion happens on a thread of its own.
      // ponytail: one short-lived thread per collective (~tens of us);
      // a completion pool if collectives per second ever make it show.
      complete(work, error);
    };
    if (sync_) {
      task();
    } else {
      Stream& st = *streams_[stream];
      {
        std::lock_guard<std::mutex> lock(st.mu);
        st.queue.push_back(std::move(task));
      }
      st.cv.notify_one();
    }
    return work;
  }

  static void complete(const c10::intrusive_ptr<RinglinkWork>& work, std::exception_ptr error) {
    std::thread([work, error] {
      completing = work.get();  // collectives issued by callbacks become its children
      if (error) work->fail(error);
      else work->succeed();
      completing = nullptr;
    }).detach();
  }

  c10::intrusive_ptr<c10d::Work> enqueue_ordered(const c10::intrusive_ptr<RinglinkWork>& work,
                                                 std::function<void()> fn) {
    if (completing) {
      work->key = completing->key;
      size_t depth = 0;
      while (depth < work->key.size() && work->key[depth]) ++depth;
      TORCH_CHECK(depth < work->key.size(), "ringlink: callbacks nested too deeply for ordering");
      work->key[depth] = ++completing->children;
    } else {
      work->key[0] = ++next_main_;
    }
    {
      std::lock_guard<std::mutex> lock(ready_mu_);
      ready_.emplace(work->key, Ready{work, std::move(fn)});
    }
    ready_cv_.notify_one();
    return work;
  }

  // Each round: every rank all-gathers the smallest kMaxIds ids it has
  // ready, and all run the smallest id present on every rank. Rounds are
  // collectives on their own mesh, so all ranks run them in lockstep.
  void negotiate_loop() {
    constexpr size_t kMaxIds = 32;
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    ringlink::Communicator& control = *streams_[1]->comm;
    for (;;) {
      std::vector<uint32_t> mine(kMaxIds * 4, kNone);
      {
        std::unique_lock<std::mutex> lock(ready_mu_);
        ready_cv_.wait(lock, [this] { return stop_ || !ready_.empty(); });
        if (ready_.empty()) return;  // stopped and drained
        size_t i = 0;
        for (auto it = ready_.begin(); it != ready_.end() && i < kMaxIds; ++it, ++i)
          std::copy(it->first.begin(), it->first.end(), mine.begin() + i * 4);
      }
      std::vector<uint32_t> all(mine.size() * size_);
      try {
        control.allgather(mine.data(), all.data(), mine.size(), DataType::i32);
      } catch (...) {
        fail_all(std::current_exception());
        return;
      }
      // The smallest of rank 0's ids that every other rank also listed.
      std::array<uint32_t, 4> chosen{};
      bool found = false;
      for (size_t i = 0; i < kMaxIds && !found; ++i) {
        const uint32_t* id = &all[i * 4];
        if (id[0] == kNone) break;
        bool everywhere = true;
        for (int r = 1; r < size_ && everywhere; ++r) {
          bool has = false;
          for (size_t j = 0; j < kMaxIds && !has; ++j) has = std::equal(id, id + 4, &all[(r * kMaxIds + j) * 4]);
          everywhere = has;
        }
        if (everywhere) {
          std::copy(id, id + 4, chosen.begin());
          found = true;
        }
      }
      if (!found) continue;  // ranks are still issuing; ask again
      Ready next;
      {
        std::lock_guard<std::mutex> lock(ready_mu_);
        auto it = ready_.find(chosen);
        next = std::move(it->second);
        ready_.erase(it);
      }
      std::exception_ptr error;
      try {
        next.fn();
      } catch (...) {
        error = std::current_exception();
      }
      complete(next.work, error);
    }
  }

  void fail_all(std::exception_ptr error) {
    std::lock_guard<std::mutex> lock(ready_mu_);
    for (auto& [key, r] : ready_) complete(r.work, error);
    ready_.clear();
  }

  void forget(std::list<InFlight>::iterator it) {
    std::lock_guard<std::mutex> lock(inflight_mu_);
    inflight_.erase(it);
  }

  bool sync_ = false;
  bool negotiate_ = false;
  std::vector<std::unique_ptr<Stream>> streams_;
  // Negotiate mode: collectives waiting for every rank to have them ready.
  struct Ready {
    c10::intrusive_ptr<RinglinkWork> work;
    std::function<void()> fn;
  };
  std::mutex ready_mu_;
  std::condition_variable ready_cv_;
  std::map<std::array<uint32_t, 4>, Ready> ready_;
  bool stop_ = false;
  std::atomic<uint32_t> next_main_{0};
  std::thread executor_;
  // Callbacks (e.g. PowerSGD's) issue collectives from completion threads.
  std::atomic<size_t> next_allreduce_{0};
  std::mutex inflight_mu_;
  std::list<InFlight> inflight_;
};

c10::intrusive_ptr<c10d::Backend> create(const c10::intrusive_ptr<c10d::Store>& store, int64_t rank,
                                         int64_t size, double timeout_s) {
  return c10::make_intrusive<ProcessGroupRinglink>(store, static_cast<int>(rank), static_cast<int>(size),
                                                   std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000)));
}

}  // namespace

// Direct access to a Communicator, without torch.distributed: a process
// group has a fixed size for its lifetime, while elastic training (M10)
// rebuilds the communicator over a different set of ranks after a failure.
class PyCommunicator {
 public:
  PyCommunicator(int rank, int world, const std::string& master_addr, int master_port, uint64_t job_id,
                 int64_t timeout_ms, int64_t connect_timeout_ms, std::optional<std::array<double, 3>> model) {
    ringlink::Options o = ringlink::Options::from_env();
    o.rank = rank;
    o.world = world;
    o.master_addr = master_addr;
    o.master_port = static_cast<uint16_t>(master_port);
    o.job_id = job_id;
    o.timeout = std::chrono::milliseconds(timeout_ms);
    o.connect_timeout = std::chrono::milliseconds(connect_timeout_ms);
    std::optional<ringlink::CostModel> known;
    if (model) known = ringlink::CostModel{(*model)[0], (*model)[1], (*model)[2]};
    py::gil_scoped_release nogil;  // rendezvous blocks; let other Python threads run
    comm_ = std::make_unique<ringlink::Communicator>(o, known ? &*known : nullptr);
  }

  void allreduce(at::Tensor t, const std::string& op) {
    check_tensor(t);
    TORCH_CHECK(t.is_contiguous(), "ringlink: tensor must be contiguous");
    ReduceOp rop = op == "sum" ? ReduceOp::sum : op == "max" ? ReduceOp::max : op == "min" ? ReduceOp::min
                 : throw std::invalid_argument("op must be sum, max or min");
    DataType dt = to_dtype(t);
    py::gil_scoped_release nogil;
    comm_->allreduce(t.data_ptr(), t.numel(), dt, rop);
  }

  void broadcast(at::Tensor t, int root) {
    check_tensor(t);
    TORCH_CHECK(t.is_contiguous(), "ringlink: tensor must be contiguous");
    DataType dt = to_dtype(t);
    py::gil_scoped_release nogil;
    comm_->broadcast(t.data_ptr(), t.numel(), dt, root);
  }

  void barrier() {
    py::gil_scoped_release nogil;
    comm_->barrier();
  }

  int rank() const { return comm_->rank(); }
  int world() const { return comm_->world(); }
  std::array<double, 3> model() const { return {comm_->model().alpha, comm_->model().beta, comm_->model().gamma}; }

 private:
  std::unique_ptr<ringlink::Communicator> comm_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("create_backend", &create, "Create a ringlink c10d backend",
        py::arg("store"), py::arg("rank"), py::arg("size"), py::arg("timeout_s"));
  py::class_<PyCommunicator>(m, "Communicator")
      .def(py::init<int, int, const std::string&, int, uint64_t, int64_t, int64_t,
                    std::optional<std::array<double, 3>>>(),
           py::arg("rank"), py::arg("world"), py::arg("master_addr"), py::arg("master_port"), py::arg("job_id"),
           py::arg("timeout_ms") = 30000, py::arg("connect_timeout_ms") = 60000, py::arg("model") = py::none())
      .def("allreduce", &PyCommunicator::allreduce, py::arg("tensor"), py::arg("op") = "sum")
      .def("broadcast", &PyCommunicator::broadcast, py::arg("tensor"), py::arg("root") = 0)
      .def("barrier", &PyCommunicator::barrier)
      .def_property_readonly("rank", &PyCommunicator::rank)
      .def_property_readonly("world", &PyCommunicator::world)
      .def_property_readonly("model", &PyCommunicator::model);
}
