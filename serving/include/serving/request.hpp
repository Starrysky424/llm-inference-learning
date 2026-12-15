
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace serving {

class RequestError : public std::runtime_error {
  public:
    RequestError(int status_code, const std::string & message) :
        std::runtime_error(message),
        status_code_(status_code) {}

    [[nodiscard]] int status_code() const noexcept { return status_code_; }

  private:
    int status_code_;
};

struct SamplingParams {
    float         temperature = 1.0f;
    std::size_t   top_k       = 0;
    float         top_p       = 1.0f;
    std::uint32_t seed        = 42;
    bool          greedy      = false;
};

struct InferenceRequest {
    std::string    prompt;
    std::uint32_t  max_new_tokens = 128;
    bool           stream         = false;
    SamplingParams sampling;
};

struct InferenceResult {
    std::string   text;
    std::uint32_t generated_tokens = 0;
};

struct RequestLimits {
    std::size_t   max_json_bytes   = 2 * 1024 * 1024;
    std::size_t   max_prompt_bytes = 1 * 1024 * 1024;
    std::uint32_t max_new_tokens   = 4096;
    std::size_t   max_top_k        = 100000;
};

void validate_inference_request(const InferenceRequest & request, const RequestLimits & limits = {});

using RegistrationId = std::uint64_t;
using RequestId      = std::uint64_t;

enum class RequestState : std::uint8_t { Waiting, Running, Finished, Cancelled, Timeout, Error };

[[nodiscard]] const char * to_string(RequestState state) noexcept;

class Request {
  public:
    using Clock = std::chrono::steady_clock;

    Request(RequestId id, RegistrationId registration_id, InferenceRequest input);

    Request(const Request &)             = delete;
    Request & operator=(const Request &) = delete;

    [[nodiscard]] RequestId id() const noexcept;

    [[nodiscard]] RegistrationId registration_id() const noexcept;

    [[nodiscard]] RequestState state() const;

    [[nodiscard]] bool is_terminal() const;

    // Waiting -> Running
    bool try_start();

    // Running -> Finished
    bool try_finish(InferenceResult result);

    // Waiting / Running -> Cancelled
    bool try_cancel();

    // Waiting / Running -> Timeout
    bool try_timeout();

    // Waiting / Running -> Error
    bool try_fail(int status_code, std::string message);

    // 资源释放前返回输入副本，释放后返回 nullopt。
    [[nodiscard]] std::optional<InferenceRequest> input() const;

    [[nodiscard]] std::optional<InferenceResult> result() const;

    [[nodiscard]] std::string error_message() const;

    [[nodiscard]] int status_code() const;

    [[nodiscard]] Clock::time_point created_at() const noexcept;

    [[nodiscard]] Clock::time_point updated_at() const;

    // 非终态返回 nullopt。
    [[nodiscard]] std::optional<Clock::time_point> finished_at() const;

    // 只允许终态请求释放资源。
    // 重复调用不会重复释放。
    bool release_resources();

    [[nodiscard]] bool resources_released() const;

  private:
    static bool is_terminal_state(RequestState state) noexcept;

  private:
    const RequestId      id_;
    const RegistrationId registration_id_;

    mutable std::mutex mutex_;

    RequestState state_{ RequestState::Waiting };

    InferenceRequest input_;

    std::optional<InferenceResult> result_;

    std::string error_message_;

    int status_code_{ 0 };

    const Clock::time_point created_at_;

    Clock::time_point updated_at_;

    std::optional<Clock::time_point> finished_at_;

    bool resources_released_{ false };
};

}  // namespace serving
