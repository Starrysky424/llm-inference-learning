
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

    // 原有基准测试接口。
    LlamaGenerationResult generate(const std::string & prompt, int32_t max_new_tokens);

    // 原有非流式 Serving 接口。
    LlamaGenerationResult generate(const InferenceRequest & request, const CancelCheck & should_cancel) override;

    // 新增：真正逐 Token 输出。
    LlamaGenerationResult generate(const InferenceRequest & request,
                                   const CancelCheck &      should_cancel,
                                   const TokenCallback &    on_token) override;

    bool is_loaded() const noexcept;

  private:
    LlamaGenerationResult generate_impl(const std::string &   prompt,
                                        int32_t               max_new_tokens,
                                        const CancelCheck &   should_cancel,
                                        const TokenCallback & on_token);

    std::string token_to_piece(llama_token token) const;

  private:
    llama_model *       model_   = nullptr;
    llama_context *     context_ = nullptr;
    const llama_vocab * vocab_   = nullptr;

    LlamaBackendConfig config_;

    bool backend_initialized_ = false;
};

}  // namespace serving
