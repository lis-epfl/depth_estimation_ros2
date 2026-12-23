// A few threads that live as long as the node. Starting new threads for the small pieces of work of every image set takes longer than some of the pieces.
#pragma once
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace depth_estimation {

class Workers {
 public:
  explicit Workers(int threads) {                                              // (fewer if the system gives no more; without any, Run() does the work itself)
    try {
      for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { Loop(); });
    } catch (const std::system_error&) {
    }
  }
  ~Workers() { Finish(); }
  // Ends the threads. What has been given to Run() is still done, and what these jobs give to it themselves. If the jobs reach this object through a
  // pointer of the caller, Finish() has to come before that pointer is cleared (unique_ptr::reset() clears it first and then waits for the jobs).
  void Finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& t : threads_) t.join();
    threads_.clear();                                                          // (from now on Run() does the work itself)
  }
  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;

  // f() in one of the threads. The future has its result or its exception; unlike the one of std::async it does not wait when it is thrown away.
  template <class F>
  auto Run(F f) -> std::future<decltype(f())> {
    auto task = std::make_shared<std::packaged_task<decltype(f())()>>(std::move(f));
    auto result = task->get_future();
    if (threads_.empty()) {
      (*task)();
      return result;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_.emplace_back([task] { (*task)(); });
    }
    cv_.notify_one();
    return result;
  }

  // f(0) .. f(n - 1) at the same time, f(0) in the calling thread. Comes back when all of them are done (with the first exception, if there was one).
  template <class F>
  void ForEach(int n, const F& f) {
    std::vector<std::future<void>> rest;
    std::exception_ptr wrong;
    try {
      rest.reserve(static_cast<size_t>(n));
      for (int i = 1; i < n; ++i) rest.push_back(Run([&f, i] { f(i); }));
      f(0);
    } catch (...) {
      wrong = std::current_exception();
    }
    for (std::future<void>& r : rest) {                                        // (f and what it works on live in the caller: nothing may still run behind this)
      try {
        r.get();
      } catch (...) {
        if (!wrong) wrong = std::current_exception();
      }
    }
    if (wrong) std::rethrow_exception(wrong);
  }

 private:
  void Loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
        if (jobs_.empty()) return;
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      job();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> jobs_;
  bool stop_ = false;
  std::vector<std::thread> threads_;                                           // (last: they use the members above)
};

}  // namespace depth_estimation
