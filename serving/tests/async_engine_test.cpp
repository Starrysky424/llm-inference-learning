#include "serving/async_engine.hpp"
#include "test_common.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace {

class FakeBackend final : public serving::InferenceBackend {
  public:
    enum class Mode { Immediate, BlockUntilCancelled };

    explicit FakeBackend(Mode mode = Mode::Immediate) : mode_(mode) {}

    serving::LlamaGenerationResult generate(const serving::InferenceRequest & request,
                                            const CancelCheck &               should_cancel) override {
        return generate(request, should_cancel, {});
    }

    serving::LlamaGenerationResult generate(const serving::InferenceRequest & request,
                                            const CancelCheck &               should_cancel,
                                            const serving::InferenceBackend::TokenCallback &    on_token) override {
        if (should_cancel && should_cancel()) {
            throw serving::InferenceCancelled();
        }

        ++calls_;
        ++started_;

        if (mode_ == Mode::BlockUntilCancelled) {
            while (true) {
                if (should_cancel && should_cancel()) {
                    ++cancelled_;
                    throw serving::InferenceCancelled();
                }

                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        if (request.stream && on_token) {
            on_token("he");
            on_token("llo");
        }

        serving::LlamaGenerationResult result;
        result.text             = request.stream ? "hello" : "fake inference result";
        result.prompt_tokens    = 2;
        result.generated_tokens = request.stream ? 2 : 3;

        return result;
    }

    int calls() const noexcept { return calls_.load(); }
    int started() const noexcept { return started_.load(); }
    int cancelled() const noexcept { return cancelled_.load(); }

  private:
    Mode             mode_;
    std::atomic<int> calls_{ 0 };
    std::atomic<int> started_{ 0 };
    std::atomic<int> cancelled_{ 0 };
};

serving::InferenceRequest make_input(bool stream = false) {
    serving::InferenceRequest input;
    input.prompt         = "hello";
    input.max_new_tokens = 3;
    input.stream         = stream;
    return input;
}

}  // namespace

int main() {
    // --------------------------------------------------------
    // Test 1: 正常请求能够被 Worker 执行并交付结果。
    // --------------------------------------------------------
    {
        FakeBackend backend;

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 2;
        config.result_queue_capacity = 2;

        serving::AsyncEngine engine(backend, config);

        auto request = std::make_shared<serving::Request>(1, 100, make_input());

        SERVING_CHECK(request->state() == serving::RequestState::Waiting);
        SERVING_CHECK(engine.submit(request));

        auto completion = engine.wait_pop_result();

        SERVING_CHECK(completion.has_value());
        SERVING_CHECK(completion->request == request);
        SERVING_CHECK(completion->type == serving::InferenceEventType::Completed);
        SERVING_CHECK(request->state() == serving::RequestState::Finished);

        auto result = request->result();
        SERVING_CHECK(result.has_value());
        SERVING_CHECK(result->text == "fake inference result");
        SERVING_CHECK(result->generated_tokens == 3);
        SERVING_CHECK(backend.calls() == 1);

        engine.stop();
    }

    // --------------------------------------------------------
    // Test 2: 已取消的 Waiting 请求不会启动推理。
    // --------------------------------------------------------
    {
        FakeBackend backend;

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 2;
        config.result_queue_capacity = 2;

        serving::AsyncEngine engine(backend, config);

        auto cancelled_request = std::make_shared<serving::Request>(2, 100, make_input());

        SERVING_CHECK(cancelled_request->try_cancel());
        SERVING_CHECK(engine.submit(cancelled_request));

        auto completion = engine.wait_pop_result();

        SERVING_CHECK(completion.has_value());
        SERVING_CHECK(completion->request == cancelled_request);
        SERVING_CHECK(cancelled_request->state() == serving::RequestState::Cancelled);
        SERVING_CHECK(backend.calls() == 0);

        engine.stop();
    }

    // --------------------------------------------------------
    // Test 3: 流式请求按 Token 事件输出，最后是 Completed。
    // --------------------------------------------------------
    {
        FakeBackend backend;

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 2;
        config.result_queue_capacity = 4;

        serving::AsyncEngine engine(backend, config);

        auto request = std::make_shared<serving::Request>(3, 100, make_input(true));

        SERVING_CHECK(engine.submit(request));

        std::string streamed;

        while (true) {
            auto event = engine.wait_pop_result();
            SERVING_CHECK(event.has_value());

            if (event->type == serving::InferenceEventType::Token) {
                streamed += event->token;
                continue;
            }

            SERVING_CHECK(event->request == request);
            break;
        }

        SERVING_CHECK(streamed == "hello");
        SERVING_CHECK(request->state() == serving::RequestState::Finished);
        SERVING_CHECK(request->result().has_value());
        SERVING_CHECK(request->result()->text == "hello");

        engine.stop();
    }

    // --------------------------------------------------------
    // Test 4: 运行中的请求可以被取消。
    // --------------------------------------------------------
    {
        FakeBackend backend(FakeBackend::Mode::BlockUntilCancelled);

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 2;
        config.result_queue_capacity = 2;

        serving::AsyncEngine engine(backend, config);

        auto request = std::make_shared<serving::Request>(4, 100, make_input());

        SERVING_CHECK(engine.submit(request));

        while (backend.started() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        SERVING_CHECK(request->try_cancel());

        auto completion = engine.wait_pop_result();

        SERVING_CHECK(completion.has_value());
        SERVING_CHECK(completion->request == request);
        SERVING_CHECK(request->state() == serving::RequestState::Cancelled);
        SERVING_CHECK(backend.cancelled() == 1);

        engine.stop();
    }

    // --------------------------------------------------------
    // Test 5: 任务队列满时 submit 返回 false。
    // --------------------------------------------------------
    {
        FakeBackend backend(FakeBackend::Mode::BlockUntilCancelled);

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 1;
        config.result_queue_capacity = 4;

        serving::AsyncEngine engine(backend, config);

        auto r1 = std::make_shared<serving::Request>(5, 100, make_input());
        auto r2 = std::make_shared<serving::Request>(6, 100, make_input());
        auto r3 = std::make_shared<serving::Request>(7, 100, make_input());

        SERVING_CHECK(engine.submit(r1));

        while (backend.started() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // 任务队列容量为 1：r2 占满队列，r3 被拒绝。
        SERVING_CHECK(engine.submit(r2));
        SERVING_CHECK(!engine.submit(r3));

        SERVING_CHECK(r1->try_cancel());
        SERVING_CHECK(r2->try_cancel());

        int completions = 0;

        while (completions < 2) {
            auto event = engine.wait_pop_result();
            SERVING_CHECK(event.has_value());

            if (event->type == serving::InferenceEventType::Completed) {
                ++completions;
            }
        }

        engine.stop();
    }

    // --------------------------------------------------------
    // Test 6: stop() 时在途和排队请求都进入终态并释放资源。
    // --------------------------------------------------------
    {
        FakeBackend backend(FakeBackend::Mode::BlockUntilCancelled);

        serving::AsyncEngineConfig config;
        config.task_queue_capacity   = 4;
        config.result_queue_capacity = 2;

        serving::AsyncEngine engine(backend, config);

        auto r1 = std::make_shared<serving::Request>(8, 100, make_input());
        auto r2 = std::make_shared<serving::Request>(9, 100, make_input());

        SERVING_CHECK(engine.submit(r1));

        while (backend.started() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        SERVING_CHECK(engine.submit(r2));

        engine.stop();

        SERVING_CHECK(r1->is_terminal());
        SERVING_CHECK(r1->state() == serving::RequestState::Cancelled);
        SERVING_CHECK(r2->is_terminal());
        SERVING_CHECK(r2->state() == serving::RequestState::Cancelled);
    }

    std::cout << "AsyncEngine test passed\n";
    return 0;
}
