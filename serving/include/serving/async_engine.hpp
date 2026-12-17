
#pragma once

#include "serving/backend.hpp"
#include "serving/bounded_queue.hpp"
#include "serving/request.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <thread>

namespace serving {

struct AsyncEngineConfig {
    std::size_t task_queue_capacity   = 32;
    std::size_t result_queue_capacity = 32;
};

struct InferenceCompletion {
    std::shared_ptr<Request> request;
};

class AsyncEngine {
  public:
    AsyncEngine(InferenceBackend & backend, AsyncEngineConfig config = {});

    ~AsyncEngine();

    AsyncEngine(const AsyncEngine &)             = delete;
    AsyncEngine & operator=(const AsyncEngine &) = delete;

    // EventLoop 线程调用。
    // 非阻塞提交，队列满时返回 false。
    bool submit(const std::shared_ptr<Request> & request);

    // EventLoop 定时消费结果。
    std::optional<InferenceCompletion> try_pop_result();

    // 用于测试或需要阻塞等待结果的调用者。
    std::optional<InferenceCompletion> wait_pop_result();

    void stop();

    [[nodiscard]] std::size_t pending_tasks() const;
    [[nodiscard]] std::size_t pending_results() const;

  private:
    struct Task {
        std::shared_ptr<Request> request;
    };

    void worker_loop();

    void publish_completion(const std::shared_ptr<Request> & request);

  private:
    InferenceBackend & backend_;

    BoundedQueue<Task>                task_queue_;
    BoundedQueue<InferenceCompletion> result_queue_;

    std::atomic<bool> stopping_{ false };

    std::thread worker_;
};

}  // namespace serving
