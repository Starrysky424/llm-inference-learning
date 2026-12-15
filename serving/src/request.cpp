
#include "serving/request.hpp"

#include <cctype>
#include <cmath>
#include <utility>

namespace serving {

void validate_inference_request(const InferenceRequest & request, const RequestLimits & limits) {
    if (limits.max_json_bytes == 0 || limits.max_prompt_bytes == 0 || limits.max_new_tokens == 0) {
        throw std::invalid_argument("Request limits must be greater than zero");
    }

    if (request.prompt.empty()) {
        throw RequestError(400, "prompt cannot be empty");
    }

    bool has_non_whitespace = false;

    for (unsigned char ch : request.prompt) {
        if (!std::isspace(ch)) {
            has_non_whitespace = true;
            break;
        }
    }

    if (!has_non_whitespace) {
        throw RequestError(400, "prompt cannot contain only whitespace");
    }

    if (request.prompt.size() > limits.max_prompt_bytes) {
        throw RequestError(413, "prompt exceeds configured size limit");
    }

    if (request.max_new_tokens == 0 || request.max_new_tokens > limits.max_new_tokens) {
        throw RequestError(400, "max_new_tokens is outside the allowed range");
    }

    if (!std::isfinite(request.sampling.temperature) || request.sampling.temperature <= 0.0f) {
        throw RequestError(400, "temperature must be finite and greater than zero");
    }

    if (request.sampling.top_k > limits.max_top_k) {
        throw RequestError(400, "top_k exceeds configured limit");
    }

    if (!std::isfinite(request.sampling.top_p) || request.sampling.top_p <= 0.0f || request.sampling.top_p > 1.0f) {
        throw RequestError(400, "top_p must be in the range (0, 1]");
    }
}

const char * to_string(RequestState state) noexcept {
    switch (state) {
        case RequestState::Waiting:
            return "Waiting";

        case RequestState::Running:
            return "Running";

        case RequestState::Finished:
            return "Finished";

        case RequestState::Cancelled:
            return "Cancelled";

        case RequestState::Timeout:
            return "Timeout";

        case RequestState::Error:
            return "Error";
    }

    return "Unknown";
}

Request::Request(RequestId id, RegistrationId registration_id, InferenceRequest input) :
    id_(id),
    registration_id_(registration_id),
    input_(std::move(input)),
    created_at_(Clock::now()),
    updated_at_(created_at_) {}

RequestId Request::id() const noexcept {
    return id_;
}

RegistrationId Request::registration_id() const noexcept {
    return registration_id_;
}

bool Request::is_terminal_state(RequestState state) noexcept {
    return state == RequestState::Finished || state == RequestState::Cancelled || state == RequestState::Timeout ||
           state == RequestState::Error;
}

RequestState Request::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

bool Request::is_terminal() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return is_terminal_state(state_);
}

bool Request::try_start() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (state_ != RequestState::Waiting || resources_released_) {
        return false;
    }

    state_      = RequestState::Running;
    updated_at_ = Clock::now();

    return true;
}

bool Request::try_finish(InferenceResult result) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (state_ != RequestState::Running || resources_released_) {
        return false;
    }

    // 先保存结果，再转换状态。
    // 如果保存结果发生异常，状态仍然保持 Running。
    result_ = std::move(result);

    const auto now = Clock::now();

    state_       = RequestState::Finished;
    updated_at_  = now;
    finished_at_ = now;

    return true;
}

bool Request::try_cancel() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (is_terminal_state(state_) || resources_released_) {
        return false;
    }

    const auto now = Clock::now();

    state_       = RequestState::Cancelled;
    updated_at_  = now;
    finished_at_ = now;

    return true;
}

bool Request::try_timeout() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (is_terminal_state(state_) || resources_released_) {
        return false;
    }

    const auto now = Clock::now();

    state_       = RequestState::Timeout;
    updated_at_  = now;
    finished_at_ = now;

    return true;
}

bool Request::try_fail(int status_code, std::string message) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (is_terminal_state(state_) || resources_released_) {
        return false;
    }

    // 保存异常信息后再进入 Error 状态。
    error_message_ = std::move(message);
    status_code_   = status_code;

    const auto now = Clock::now();

    state_       = RequestState::Error;
    updated_at_  = now;
    finished_at_ = now;

    return true;
}

std::optional<InferenceRequest> Request::input() const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (resources_released_) {
        return std::nullopt;
    }

    return input_;
}

std::optional<InferenceResult> Request::result() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return result_;
}

std::string Request::error_message() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_message_;
}

int Request::status_code() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_code_;
}

Request::Clock::time_point Request::created_at() const noexcept {
    return created_at_;
}

Request::Clock::time_point Request::updated_at() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return updated_at_;
}

std::optional<Request::Clock::time_point> Request::finished_at() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return finished_at_;
}

bool Request::release_resources() {
    std::lock_guard<std::mutex> lock(mutex_);

    // 只允许终态请求释放资源。
    if (!is_terminal_state(state_)) {
        return false;
    }

    // 幂等：重复释放直接返回 false。
    if (resources_released_) {
        return false;
    }

    input_.prompt.clear();
    result_.reset();

    resources_released_ = true;

    return true;
}

bool Request::resources_released() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resources_released_;
}

}  // namespace serving
