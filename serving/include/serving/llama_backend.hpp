
#pragma once

#include "llama.h"
#include "serving/backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace serving {

struct LlamaBackendConfig {
    uint32_t n_ctx     = 4096;
    uint32_t n_batch   = 2048;
    int32_t  n_threads = 4;
};

class LlamaBackend final : public InferenceBackend {
  public:
    LlamaBackend();
    ~LlamaBackend() override;

    LlamaBackend(const LlamaBackend &)             = delete;
    LlamaBackend & operator=(const LlamaBackend &) = delete;

    bool load(const std::string & model_path, const LlamaBackendConfig & config);

    // 保留原有接口，供 serving_bench 使用。
    LlamaGenerationResult generate(const std::string & prompt, int32_t max_new_tokens);

    // 异步 Serving 使用的接口。
    LlamaGenerationResult generate(const InferenceRequest & request, const CancelCheck & should_cancel) override;

    bool is_loaded() const noexcept;

  private:
    LlamaGenerationResult generate_impl(const std::string & prompt,
                                        int32_t             max_new_tokens,
                                        const CancelCheck & should_cancel);

    std::string token_to_piece(llama_token token) const;

  private:
    llama_model *       model_   = nullptr;
    llama_context *     context_ = nullptr;
    const llama_vocab * vocab_   = nullptr;

    LlamaBackendConfig config_;

    bool backend_initialized_ = false;
};

}  // namespace serving
