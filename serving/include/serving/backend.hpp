
#pragma once

#include "serving/request.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <string_view>

namespace serving {

struct LlamaGenerationResult {
    std::string text;

    int32_t prompt_tokens    = 0;
    int32_t generated_tokens = 0;

    double ttft_ms           = 0.0;
    double tpot_ms           = 0.0;
    double tokens_per_second = 0.0;
};

class InferenceCancelled : public std::exception {
  public:
    const char * what() const noexcept override { return "inference cancelled"; }
};

class InferenceBackend {
  public:
    using CancelCheck = std::function<bool()>;

    // TokenCallback 接收已经完成 UTF-8 边界整理的文本。
    // string_view 仅在本次回调执行期间有效。
    using TokenCallback = std::function<void(std::string_view)>;

    virtual ~InferenceBackend() = default;

    // 原有非流式接口。
    virtual LlamaGenerationResult generate(const InferenceRequest & request, const CancelCheck & should_cancel) = 0;

    // 流式接口。
    //
    // 默认实现兼容旧 Backend：
    // 先执行完整推理，再将完整结果作为一个文本块回调。
    //
    // LlamaBackend 会覆盖此接口，实现真正逐 Token 输出。
    virtual LlamaGenerationResult generate(const InferenceRequest & request,
                                           const CancelCheck &      should_cancel,
                                           const TokenCallback &    on_token) {
        LlamaGenerationResult result = generate(request, should_cancel);

        if (on_token && !result.text.empty()) {
            on_token(result.text);
        }

        return result;
    }
};

}  // namespace serving
