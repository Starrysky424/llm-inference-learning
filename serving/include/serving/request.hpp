
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace serving {

// 请求错误。
// status_code 用于后续 HTTP 层生成对应的错误响应。
class RequestError : public std::runtime_error {
  public:
    RequestError(int status_code, const std::string & message) :
        std::runtime_error(message),
        status_code_(status_code) {}

    [[nodiscard]] int status_code() const noexcept { return status_code_; }

  private:
    int status_code_;
};

// 与 inference/include/sampler.hpp 中的 SamplerConfig 对齐。
// Serving 层不直接依赖 inference 内部实现。
struct SamplingParams {
    float temperature = 1.0f;

    // 0 表示关闭 Top-K。
    std::size_t top_k = 0;

    // 1.0 表示关闭 Top-P。
    float top_p = 1.0f;

    std::uint32_t seed = 42;

    bool greedy = false;
};

// Serving API 的内部请求表示。
// 不依赖 nlohmann::json。
struct InferenceRequest {
    std::string prompt;

    std::uint32_t max_new_tokens = 128;

    bool stream = false;

    SamplingParams sampling;
};

// Serving API 的内部推理结果表示。
// 由推理后端产生，供响应层使用。
struct InferenceResult {
    // 模型生成的文本。
    std::string text;

    // 本次生成的 Token 数量。
    std::uint32_t generated_tokens = 0;
};

// 请求参数限制。
// 这些是项目 API 的工程配置，不是 HTTP Parser 的限制。
struct RequestLimits {
    std::size_t max_json_bytes = 2 * 1024 * 1024;

    std::size_t max_prompt_bytes = 1 * 1024 * 1024;

    std::uint32_t max_new_tokens = 4096;

    std::size_t max_top_k = 100000;
};

// 对内部请求进行业务校验。
// JSON Parser 转换完成后调用。
void validate_inference_request(const InferenceRequest & request, const RequestLimits & limits = {});

}  // namespace serving
