
#include "serving/request.hpp"

#include <cctype>
#include <cmath>

namespace serving {

void validate_inference_request(const InferenceRequest & request, const RequestLimits & limits) {
    if (limits.max_json_bytes == 0 || limits.max_prompt_bytes == 0 || limits.max_new_tokens == 0) {
        throw std::invalid_argument("Request limits must be greater than zero");
    }

    // Prompt 不能为空。
    if (request.prompt.empty()) {
        throw RequestError(400, "prompt cannot be empty");
    }

    // 不允许只包含空白字符的 Prompt。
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

    // 最大生成 Token 数。
    if (request.max_new_tokens == 0 || request.max_new_tokens > limits.max_new_tokens) {
        throw RequestError(400, "max_new_tokens is outside the allowed range");
    }

    // Temperature 必须是有限正数。
    if (!std::isfinite(request.sampling.temperature) || request.sampling.temperature <= 0.0f) {
        throw RequestError(400, "temperature must be finite and greater than zero");
    }

    // Top-K 上限。
    if (request.sampling.top_k > limits.max_top_k) {
        throw RequestError(400, "top_k exceeds configured limit");
    }

    // Top-P 范围与现有 Sampler 保持一致。
    if (!std::isfinite(request.sampling.top_p) || request.sampling.top_p <= 0.0f || request.sampling.top_p > 1.0f) {
        throw RequestError(400, "top_p must be in the range (0, 1]");
    }
}

}  // namespace serving
