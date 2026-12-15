
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

namespace serving {

struct LlamaBackendConfig {
    uint32_t n_ctx     = 4096;
    uint32_t n_batch   = 2048;
    int32_t  n_threads = 4;
};

struct LlamaGenerationResult {
    std::string text;

    int32_t prompt_tokens    = 0;
    int32_t generated_tokens = 0;

    // 从开始处理请求到第一个 Token 生成完成。
    double ttft_ms = 0.0;

    // 第一个 Token 到最后一个 Token 之间的平均间隔。
    double tpot_ms = 0.0;

    // 从开始处理请求到生成结束的端到端吞吐量。
    double tokens_per_second = 0.0;
};

class LlamaBackend {
  public:
    LlamaBackend();
    ~LlamaBackend();

    LlamaBackend(const LlamaBackend &)             = delete;
    LlamaBackend & operator=(const LlamaBackend &) = delete;

    bool load(const std::string & model_path, const LlamaBackendConfig & config);

    LlamaGenerationResult generate(const std::string & prompt, int32_t max_new_tokens);

    bool is_loaded() const noexcept;

  private:
    std::string token_to_piece(llama_token token) const;

  private:
    llama_model *       model_   = nullptr;
    llama_context *     context_ = nullptr;
    const llama_vocab * vocab_   = nullptr;

    LlamaBackendConfig config_;

    bool backend_initialized_ = false;
};

}  // namespace serving
