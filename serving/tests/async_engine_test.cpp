
#include "serving/async_engine.hpp"

#include <cassert>
#include <iostream>
#include <memory>

namespace {

class FakeBackend final : public serving::InferenceBackend {
  public:
    serving::LlamaGenerationResult generate(const serving::InferenceRequest & request,
                                            const CancelCheck &               should_cancel) override {
        if (should_cancel && should_cancel()) {
            throw serving::InferenceCancelled();
        }

        ++calls_;

        serving::LlamaGenerationResult result;
        result.text             = "fake inference result";
        result.prompt_tokens    = 2;
        result.generated_tokens = 3;

        return result;
    }

    int calls() const noexcept { return calls_; }

  private:
    int calls_{ 0 };
};

}  // namespace

int main() {
    FakeBackend backend;

    serving::AsyncEngineConfig config;
    config.task_queue_capacity   = 2;
    config.result_queue_capacity = 2;

    serving::AsyncEngine engine(backend, config);

    // --------------------------------------------------------
    // Test 1: 正常请求能够被 Worker 执行并交付结果。
    // --------------------------------------------------------

    serving::InferenceRequest input;
    input.prompt         = "hello";
    input.max_new_tokens = 3;

    auto request = std::make_shared<serving::Request>(1, 100, input);

    assert(request->state() == serving::RequestState::Waiting);
    assert(engine.submit(request));

    auto completion = engine.wait_pop_result();

    assert(completion.has_value());
    assert(completion->request == request);

    assert(request->state() == serving::RequestState::Finished);

    auto result = request->result();

    assert(result.has_value());
    assert(result->text == "fake inference result");
    assert(result->generated_tokens == 3);

    assert(backend.calls() == 1);

    // --------------------------------------------------------
    // Test 2: 已取消的 Waiting 请求不会启动推理。
    // --------------------------------------------------------

    auto cancelled_request = std::make_shared<serving::Request>(2, 100, input);

    assert(cancelled_request->try_cancel());

    assert(cancelled_request->state() == serving::RequestState::Cancelled);

    assert(engine.submit(cancelled_request));

    auto cancelled_completion = engine.wait_pop_result();

    assert(cancelled_completion.has_value());
    assert(cancelled_completion->request == cancelled_request);

    assert(cancelled_request->state() == serving::RequestState::Cancelled);

    // 第二个请求被取消，没有进入 Backend。
    assert(backend.calls() == 1);

    engine.stop();

    std::cout << "AsyncEngine test passed\n";

    return 0;
}
