
#pragma once

#include "serving/request.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <string>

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

    virtual ~InferenceBackend() = default;

    virtual LlamaGenerationResult generate(const InferenceRequest & request, const CancelCheck & should_cancel) = 0;
};

}  // namespace serving
