
#include "serving/llama_backend.hpp"

#include <chrono>
#include <limits>
#include <stdexcept>

namespace serving {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(const Clock::time_point & begin, const Clock::time_point & end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

}  // namespace

LlamaBackend::LlamaBackend() {
    llama_backend_init();
    backend_initialized_ = true;
}

LlamaBackend::~LlamaBackend() {
    if (context_ != nullptr) {
        llama_free(context_);
        context_ = nullptr;
    }

    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }

    vocab_ = nullptr;

    if (backend_initialized_) {
        llama_backend_free();
    }
}

bool LlamaBackend::load(const std::string & model_path, const LlamaBackendConfig & config) {
    if (model_path.empty()) {
        throw std::invalid_argument("model path cannot be empty");
    }

    if (config.n_ctx == 0 || config.n_batch == 0 || config.n_threads <= 0) {
        throw std::invalid_argument("invalid backend configuration");
    }

    if (model_ != nullptr || context_ != nullptr) {
        throw std::runtime_error("backend has already been loaded");
    }

    config_ = config;

    // 本阶段固定使用 CPU 推理。
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers       = 0;

    model_ = llama_model_load_from_file(model_path.c_str(), model_params);

    if (model_ == nullptr) {
        throw std::runtime_error("failed to load GGUF model");
    }

    vocab_ = llama_model_get_vocab(model_);

    if (vocab_ == nullptr) {
        throw std::runtime_error("failed to get model vocabulary");
    }

    llama_context_params context_params = llama_context_default_params();

    context_params.n_ctx   = config_.n_ctx;
    context_params.n_batch = config_.n_batch;

    context_params.n_threads       = config_.n_threads;
    context_params.n_threads_batch = config_.n_threads;

    // 本程序自行计时，关闭 llama.cpp 内部性能计时。
    context_params.no_perf = true;

    context_ = llama_init_from_model(model_, context_params);

    if (context_ == nullptr) {
        throw std::runtime_error("failed to create llama context");
    }

    return true;
}

bool LlamaBackend::is_loaded() const noexcept {
    return model_ != nullptr && context_ != nullptr && vocab_ != nullptr;
}

std::string LlamaBackend::token_to_piece(llama_token token) const {
    std::vector<char> buffer(256);

    int32_t size = llama_token_to_piece(vocab_, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);

    if (size < 0) {
        buffer.resize(static_cast<size_t>(-size));

        size = llama_token_to_piece(vocab_, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    }

    if (size < 0) {
        throw std::runtime_error("failed to convert token to text");
    }

    return std::string(buffer.data(), static_cast<size_t>(size));
}

LlamaGenerationResult LlamaBackend::generate(const std::string & prompt, int32_t max_new_tokens) {
    if (!is_loaded()) {
        throw std::runtime_error("backend is not loaded");
    }

    if (prompt.empty()) {
        throw std::invalid_argument("prompt cannot be empty");
    }

    if (max_new_tokens <= 0) {
        throw std::invalid_argument("max_new_tokens must be positive");
    }

    // 每次测试前清理上一轮请求的 KV Cache 元数据。
    // 不改变 KV Cache 的分配容量。
    llama_memory_clear(llama_get_memory(context_), false);

    const auto request_start = Clock::now();

    // 1. Tokenize
    if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("prompt is too large");
    }

    const int32_t prompt_size = static_cast<int32_t>(prompt.size());

    const int32_t required_tokens = llama_tokenize(vocab_, prompt.c_str(), prompt_size, nullptr, 0, true, true);

    if (required_tokens >= 0) {
        throw std::runtime_error("unexpected tokenize result");
    }

    std::vector<llama_token> prompt_tokens(static_cast<size_t>(-required_tokens));

    const int32_t actual_tokens = llama_tokenize(vocab_, prompt.c_str(), prompt_size, prompt_tokens.data(),
                                                 static_cast<int32_t>(prompt_tokens.size()), true, true);

    if (actual_tokens < 0) {
        throw std::runtime_error("failed to tokenize prompt");
    }

    prompt_tokens.resize(static_cast<size_t>(actual_tokens));

    if (prompt_tokens.empty()) {
        throw std::runtime_error("prompt produced no tokens");
    }

    if (prompt_tokens.size() > config_.n_batch) {
        throw std::runtime_error("prompt tokens exceed configured n_batch");
    }

    if (prompt_tokens.size() + static_cast<size_t>(max_new_tokens) > config_.n_ctx) {
        throw std::runtime_error("prompt and output exceed configured n_ctx");
    }

    LlamaGenerationResult result;
    result.prompt_tokens = actual_tokens;

    // 2. Prefill
    llama_batch prompt_batch = llama_batch_get_one(prompt_tokens.data(), actual_tokens);

    const int32_t decode_result = llama_decode(context_, prompt_batch);

    if (decode_result != 0) {
        throw std::runtime_error("prompt prefill failed");
    }

    // 3. Greedy Sampling
    // 固定采样策略，避免采样随机性影响基线对比。
    llama_sampler * sampler = llama_sampler_init_greedy();

    if (sampler == nullptr) {
        throw std::runtime_error("failed to create sampler");
    }

    struct SamplerGuard {
        llama_sampler * sampler;

        ~SamplerGuard() {
            if (sampler != nullptr) {
                llama_sampler_free(sampler);
            }
        }
    } sampler_guard{ sampler };

    // 4. 生成第一个 Token
    llama_token current_token = llama_sampler_sample(sampler, context_, -1);

    if (llama_vocab_is_eog(vocab_, current_token)) {
        return result;
    }

    result.text += token_to_piece(current_token);
    result.generated_tokens = 1;

    const auto first_token_time = Clock::now();

    result.ttft_ms = elapsed_ms(request_start, first_token_time);

    auto last_token_time = first_token_time;

    // 5. Decode 后续 Token
    while (result.generated_tokens < max_new_tokens) {
        llama_batch batch = llama_batch_get_one(&current_token, 1);

        const int32_t rc = llama_decode(context_, batch);

        if (rc != 0) {
            throw std::runtime_error("decode failed");
        }

        const llama_token next_token = llama_sampler_sample(sampler, context_, -1);

        if (llama_vocab_is_eog(vocab_, next_token)) {
            break;
        }

        current_token = next_token;

        result.text += token_to_piece(current_token);
        ++result.generated_tokens;

        last_token_time = Clock::now();
    }

    // 6. 计算性能指标
    if (result.generated_tokens > 1) {
        result.tpot_ms =
            elapsed_ms(first_token_time, last_token_time) / static_cast<double>(result.generated_tokens - 1);
    }

    const double total_ms = elapsed_ms(request_start, last_token_time);

    if (total_ms > 0.0) {
        result.tokens_per_second = result.generated_tokens * 1000.0 / total_ms;
    }

    return result;
}

}  // namespace serving
