
#include "serving/async_engine.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

namespace serving {

AsyncEngine::AsyncEngine(InferenceBackend & backend, AsyncEngineConfig config) :
    backend_(backend),
    task_queue_(config.task_queue_capacity),
    result_queue_(config.result_queue_capacity) {
    worker_ = std::thread(&AsyncEngine::worker_loop, this);
}

AsyncEngine::~AsyncEngine() {
    stop();
}

bool AsyncEngine::submit(const std::shared_ptr<Request> & request) {
    if (!request || stopping_.load(std::memory_order_acquire)) {
        return false;
    }

    return task_queue_.try_push(Task{ request });
}

std::optional<InferenceCompletion> AsyncEngine::try_pop_result() {
    return result_queue_.try_pop();
}

std::optional<InferenceCompletion> AsyncEngine::wait_pop_result() {
    return result_queue_.pop_wait();
}

void AsyncEngine::publish_completion(const std::shared_ptr<Request> & request) {
    // 结果队列满时阻塞 Worker。
    // EventLoop 消费结果后才会释放队列空间。
    // 队列关闭时返回 false，服务退出不会永久阻塞。
    result_queue_.push_wait(InferenceCompletion{ request });
}

void AsyncEngine::worker_loop() {
    while (true) {
        auto task = task_queue_.pop_wait();

        if (!task.has_value()) {
            break;
        }

        const auto request = task->request;

        if (!request) {
            continue;
        }

        // 服务关闭时不再启动尚未执行的任务。
        if (stopping_.load(std::memory_order_acquire)) {
            request->try_cancel();

            if (request->is_terminal()) {
                publish_completion(request);
            }

            continue;
        }

        // Waiting -> Running。
        // 若连接关闭时请求已经被取消，这里会返回 false。
        if (!request->try_start()) {
            if (request->is_terminal()) {
                publish_completion(request);
            }

            continue;
        }

        try {
            const auto input = request->input();

            if (!input.has_value()) {
                request->try_fail(500, "request input has already been released");

                publish_completion(request);
                continue;
            }

            const auto generation = backend_.generate(*input, [this, request] {
                return stopping_.load(std::memory_order_acquire) || request->state() != RequestState::Running;
            });

            // 只有仍处于 Running 的请求才能进入 Finished。
            InferenceResult result;
            result.text = generation.text;

            result.generated_tokens = static_cast<std::uint32_t>(generation.generated_tokens);

            request->try_finish(std::move(result));

        } catch (const InferenceCancelled &) {
            // 如果取消来自服务关闭，则补充转换状态。
            // 如果连接关闭或超时已经先完成状态转换，
            // try_cancel() 会失败，不会覆盖原终态。
            request->try_cancel();

        } catch (const std::exception & error) {
            request->try_fail(500, error.what());

        } catch (...) {
            request->try_fail(500, "unknown inference exception");
        }

        if (request->is_terminal()) {
            publish_completion(request);
        }
    }
}

void AsyncEngine::stop() {
    bool expected = false;

    if (!stopping_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        if (worker_.joinable()) {
            worker_.join();
        }

        return;
    }

    // 先关闭任务队列：
    // Worker 不再等待新任务，已有任务会被取出并取消。
    task_queue_.close();

    // 关闭结果队列：
    // 若 Worker 正阻塞在 push_wait()，立即唤醒它。
    result_queue_.close();

    if (worker_.joinable()) {
        worker_.join();
    }
}

std::size_t AsyncEngine::pending_tasks() const {
    return task_queue_.size();
}

std::size_t AsyncEngine::pending_results() const {
    return result_queue_.size();
}

}  // namespace serving
