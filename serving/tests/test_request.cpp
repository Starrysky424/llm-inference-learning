#include "serving/request.hpp"
#include "test_common.hpp"

#include <string>

namespace {

serving::InferenceRequest make_input() {
    serving::InferenceRequest input;
    input.prompt         = "hello";
    input.max_new_tokens = 8;
    return input;
}

bool throws_request_error(int expected_status, const serving::InferenceRequest & input,
                          const serving::RequestLimits & limits = {}) {
    try {
        serving::validate_inference_request(input, limits);
    } catch (const serving::RequestError & error) {
        return error.status_code() == expected_status;
    } catch (...) {
    }
    return false;
}

}  // namespace

int main() {
    using serving::Request;
    using serving::RequestState;

    // 正常状态转移：Waiting -> Running -> Finished。
    {
        Request request(1, 10, make_input());

        SERVING_CHECK(request.state() == RequestState::Waiting);
        SERVING_CHECK(!request.is_terminal());

        SERVING_CHECK(request.try_start());
        SERVING_CHECK(request.state() == RequestState::Running);
        SERVING_CHECK(!request.try_start());

        serving::InferenceResult result;
        result.text             = "world";
        result.generated_tokens = 3;

        SERVING_CHECK(request.try_finish(result));
        SERVING_CHECK(request.state() == RequestState::Finished);
        SERVING_CHECK(request.is_terminal());
        SERVING_CHECK(request.finished_at().has_value());

        const auto stored = request.result();
        SERVING_CHECK(stored.has_value());
        SERVING_CHECK(stored->text == "world");

        // 终态只能到达一次。
        SERVING_CHECK(!request.try_finish(result));
        SERVING_CHECK(!request.try_cancel());
        SERVING_CHECK(!request.try_timeout());
        SERVING_CHECK(!request.try_fail(500, "late error"));
        SERVING_CHECK(request.state() == RequestState::Finished);
    }

    // Waiting 状态可取消 / 超时 / 失败。
    {
        Request request(2, 10, make_input());
        SERVING_CHECK(request.try_cancel());
        SERVING_CHECK(request.state() == RequestState::Cancelled);
        SERVING_CHECK(request.is_terminal());
        SERVING_CHECK(!request.try_start());
        SERVING_CHECK(!request.try_timeout());
    }
    {
        Request request(3, 10, make_input());
        SERVING_CHECK(request.try_timeout());
        SERVING_CHECK(request.state() == RequestState::Timeout);
        SERVING_CHECK(!request.try_start());
        SERVING_CHECK(!request.try_finish({}));
    }
    {
        Request request(4, 10, make_input());
        SERVING_CHECK(request.try_fail(503, "queue full"));
        SERVING_CHECK(request.state() == RequestState::Error);
        SERVING_CHECK(request.status_code() == 503);
        SERVING_CHECK(request.error_message() == "queue full");
    }

    // Running -> Timeout。
    {
        Request request(5, 10, make_input());
        SERVING_CHECK(request.try_start());
        SERVING_CHECK(request.try_timeout());
        SERVING_CHECK(request.state() == RequestState::Timeout);
        SERVING_CHECK(!request.try_finish({}));
    }

    // 资源释放只允许终态，且幂等。
    {
        Request request(6, 10, make_input());

        SERVING_CHECK(!request.release_resources());
        SERVING_CHECK(request.input().has_value());

        SERVING_CHECK(request.try_cancel());

        SERVING_CHECK(request.release_resources());
        SERVING_CHECK(request.resources_released());
        SERVING_CHECK(!request.input().has_value());
        SERVING_CHECK(!request.release_resources());
        SERVING_CHECK(request.resources_released());
    }

    // 请求校验。
    {
        serving::InferenceRequest input = make_input();
        serving::validate_inference_request(input);
    }
    {
        serving::InferenceRequest input;
        input.prompt = "";
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input;
        input.prompt = "   \t\n";
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input = make_input();
        serving::RequestLimits  limits;
        limits.max_prompt_bytes = 2;
        SERVING_CHECK(throws_request_error(413, input, limits));
    }
    {
        serving::InferenceRequest input = make_input();
        input.max_new_tokens           = 0;
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input = make_input();
        input.max_new_tokens           = 10000;
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input = make_input();
        input.sampling.temperature     = 0.0f;
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input = make_input();
        input.sampling.top_p           = 1.5f;
        SERVING_CHECK(throws_request_error(400, input));
    }
    {
        serving::InferenceRequest input = make_input();
        input.sampling.top_k           = 100001;
        SERVING_CHECK(throws_request_error(400, input));
    }

    SERVING_CHECK(std::string(serving::to_string(RequestState::Timeout)) == "Timeout");

    std::cout << "Request test passed\n";
    return 0;
}
