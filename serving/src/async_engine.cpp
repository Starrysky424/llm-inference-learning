
#include "serving/async_engine.hpp"

#include <exception>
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

bool AsyncEngine::publish_token(const std::shared_ptr<Request> & request, std::string token) {
    if (token.empty()) {
        return true;
    }

    if (stopping_.load(std::memory_order_acquire) || request->state() != RequestState::Running) {
        return false;
    }

    InferenceCompletion event;

    event.request = request;
    event.type    = InferenceEventType::Token;
    event.token   = std::move(token);

    // 结果队列满时 Worker 阻塞。
    // EventLoop 消费事件后释放空间。
    return result_queue_.push_wait(std::move(event));
}

bool AsyncEngine::publish_completion(const std::shared_ptr<Request> & request) {
    InferenceCompletion event;

    event.request = request;
    event.type    = InferenceEventType::Completed;

    // 正常运行时结果队列满则阻塞等待 EventLoop 消费。
    // 停服时队列可能已关闭，改为非阻塞投递，避免 Worker 卡死；
    // 请求已经进入终态，剩余清理由 Server 停服收尾流程完成。
    if (stopping_.load(std::memory_order_acquire)) {
        return result_queue_.try_push(std::move(event));
    }

    return result_queue_.push_wait(std::move(event));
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

        // 服务关闭后，不再启动等待中的任务。
        if (stopping_.load(std::memory_order_acquire)) {
            request->try_cancel();

            if (request->is_terminal()) {
                publish_completion(request);
            }

            continue;
        }

        // Waiting -> Running。
        // 已经取消的请求无法启动。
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

            const auto should_cancel = [this, request] {
                return stopping_.load(std::memory_order_acquire) || request->state() != RequestState::Running;
            };

            InferenceBackend::TokenCallback on_token;

            if (input->stream) {
                on_token = [this, request](std::string_view token) {
                    if (!publish_token(request, std::string(token))) {
                        throw InferenceCancelled();
                    }
                };
            }

            // 同一 Worker 串行操作共享 Backend / llama_context。
            const auto generation = backend_.generate(*input, should_cancel, on_token);

            InferenceResult result;

            result.text = generation.text;

            result.generated_tokens = static_cast<std::uint32_t>(generation.generated_tokens);

            // 如果取消已经先发生，try_finish 会失败。
            request->try_finish(std::move(result));

        } catch (const InferenceCancelled &) {
            // 不覆盖已经发生的 Cancelled / Timeout。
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

    // 关闭任务队列，唤醒 Worker。
    task_queue_.close();

    // 关闭结果队列，唤醒可能阻塞在 push_wait 的 Worker。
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
