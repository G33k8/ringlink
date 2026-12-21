// ringlink as a torch.distributed backend.
//
// DDP needs four collectives from a CPU backend: allreduce (every gradient
// bucket, every step), broadcast (parameters at start-up, buffers before
// each forward), allgather (shape checks at start-up) and barrier. All of
// them return a Work whose future DDP chains on, so they must run
// asynchronously: each call is queued to one progress thread that owns the
// Communicator, and returns at once. DDP keeps computing gradients for the
// next bucket while earlier buckets are on the wire.
#include <torch/extension.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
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
    // torchrun's TCPStore already owns MASTER_PORT, so rank 0 picks a free
    // port for ringlink's own rendezvous and publishes it through the
    // store, with a random job id so two process groups never cross.
    ringlink::Options o = ringlink::Options::from_env();
    o.rank = rank;
    o.world = size;
    o.timeout = timeout;
    if (rank == 0) {
      std::random_device rd;
      uint64_t job = (static_cast<uint64_t>(rd()) << 32) | rd();
      std::string value = std::to_string(free_port()) + " " + std::to_string(job);
      store->set("ringlink_rendezvous", std::vector<uint8_t>(value.begin(), value.end()));
    }
    auto bytes = store->get("ringlink_rendezvous");
    std::string value(bytes.begin(), bytes.end());
    size_t space = value.find(' ');
    o.master_port = static_cast<uint16_t>(std::stoi(value.substr(0, space)));
    o.job_id = std::stoull(value.substr(space + 1));
    comm_ = std::make_unique<ringlink::Communicator>(o);

    // RINGLINK_SYNC=1 runs every collective in the calling thread: the
    // baseline for measuring how much the async progress thread overlaps.
    const char* sync = std::getenv("RINGLINK_SYNC");
    sync_ = sync && std::string(sync) == "1";
    if (!sync_) worker_ = std::thread([this] { loop(); });
  }

  ~ProcessGroupRinglink() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  const std::string getBackendName() const override { return "ringlink"; }

  c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor>& tensors,
                                           const c10d::AllreduceOptions& opts) override {
    check_single(tensors);
    at::Tensor t = tensors[0];
    DataType dt = to_dtype(t);
    ReduceOp op = to_op(opts.reduceOp);
    return enqueue(c10d::OpType::ALLREDUCE, {t}, [this, t, dt, op] {
      at::Tensor c = t.contiguous();
      comm_->allreduce(c.data_ptr(), c.numel(), dt, op);
      if (!c.is_same(t)) t.copy_(c);
    });
  }

  c10::intrusive_ptr<c10d::Work> broadcast(std::vector<at::Tensor>& tensors,
                                           const c10d::BroadcastOptions& opts) override {
    check_single(tensors);
    at::Tensor t = tensors[0];
    DataType dt = to_dtype(t);
    int root = static_cast<int>(opts.rootRank);
    return enqueue(c10d::OpType::BROADCAST, {t}, [this, t, dt, root] {
      at::Tensor c = t.contiguous();
      comm_->broadcast(c.data_ptr(), c.numel(), dt, root);
      if (!c.is_same(t)) t.copy_(c);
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
    return enqueue(c10d::OpType::ALLGATHER, outs, [this, in, outs, dt] {
      at::Tensor c = in.contiguous();
      at::Tensor flat = at::empty({static_cast<int64_t>(size_) * c.numel()}, c.options());
      comm_->allgather(c.data_ptr(), flat.data_ptr(), c.numel(), dt);
      for (int r = 0; r < size_; ++r) outs[r].copy_(flat.narrow(0, r * c.numel(), c.numel()).view_as(outs[r]));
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
    return enqueue(c10d::OpType::_ALLGATHER_BASE, {out}, [this, in, out, dt] {
      at::Tensor c = in.contiguous();
      comm_->allgather(c.data_ptr(), out.data_ptr(), c.numel(), dt);
    });
  }

  c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions& /*opts*/) override {
    return enqueue(c10d::OpType::BARRIER, {}, [this] { comm_->barrier(); });
  }

 private:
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

  c10::intrusive_ptr<c10d::Work> enqueue(c10d::OpType op, std::vector<at::Tensor> outputs,
                                         std::function<void()> fn) {
    auto work = c10::make_intrusive<RinglinkWork>(op, std::move(outputs));
    auto task = [work, fn = std::move(fn)] {
      try {
        fn();
        work->succeed();
      } catch (...) {
        work->fail(std::current_exception());
      }
    };
    if (sync_) {
      task();
    } else {
      {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(std::move(task));
      }
      cv_.notify_one();
    }
    return work;
  }

  // Collectives run strictly in call order, which every rank shares, so
  // ranks never disagree on which collective comes next.
  void loop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) return;  // stop_ and drained
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      task();
    }
  }

  std::unique_ptr<ringlink::Communicator> comm_;
  bool sync_ = false;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  bool stop_ = false;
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
