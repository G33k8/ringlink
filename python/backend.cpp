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
#include <torch/extension.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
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

 private:
  std::vector<at::Tensor> outputs_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
};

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
    if (!sync_) {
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
  }

  const std::string getBackendName() const override { return "ringlink"; }

  c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor>& tensors,
                                           const c10d::AllreduceOptions& opts) override {
    check_single(tensors);
    at::Tensor t = tensors[0];
    DataType dt = to_dtype(t);
    ReduceOp op = to_op(opts.reduceOp);
    size_t s = next_allreduce_++ % streams_.size();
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
      std::thread([work, error] {
        if (error) work->fail(error);
        else work->succeed();
      }).detach();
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

  void forget(std::list<InFlight>::iterator it) {
    std::lock_guard<std::mutex> lock(inflight_mu_);
    inflight_.erase(it);
  }

  bool sync_ = false;
  std::vector<std::unique_ptr<Stream>> streams_;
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("create_backend", &create, "Create a ringlink c10d backend",
        py::arg("store"), py::arg("rank"), py::arg("size"), py::arg("timeout_s"));
}
