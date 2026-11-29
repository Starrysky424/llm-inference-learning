
#pragma once

#include <cstddef>
#include <vector>

// KV Cache 压缩统计
struct KVCacheCompressionStats {
    std::size_t tokens_before = 0;
    std::size_t tokens_after  = 0;

    std::size_t kv_elements_before = 0;
    std::size_t kv_elements_after  = 0;

    std::size_t effective_bytes_before = 0;
    std::size_t effective_bytes_after  = 0;

    std::size_t allocated_capacity_bytes_before = 0;
    std::size_t allocated_capacity_bytes_after  = 0;

    double retained_ratio    = 1.0;
    double compression_ratio = 0.0;
};

class KVCache {
  public:
    explicit KVCache(std::size_t capacity);

    void append(const std::vector<float> & key, const std::vector<float> & value);

    const std::vector<float> & get_key(std::size_t index) const;
    const std::vector<float> & get_value(std::size_t index) const;

    std::size_t get_token_position(std::size_t index) const;

    const std::vector<float> & get_key_by_token_position(std::size_t token_position) const;

    const std::vector<float> & get_value_by_token_position(std::size_t token_position) const;

    KVCacheCompressionStats compress_recent_window(std::size_t window_size);

    std::size_t get_capacity() const noexcept;
    std::size_t get_current_length() const noexcept;
    std::size_t get_next_token_position() const noexcept;

  private:
    std::size_t calculate_effective_kv_elements() const;
    std::size_t calculate_effective_bytes() const;
    std::size_t calculate_allocated_capacity_bytes() const;

  private:
    // 每个内部 vector 保存一个 Token 的 K/V 向量
    std::vector<std::vector<float>> key_cache_;
    std::vector<std::vector<float>> value_cache_;

    // 每个缓存索引对应的原始逻辑 Token 位置
    std::vector<std::size_t> token_positions_;

    // KV Cache 的固定 K/V 维度
    std::size_t key_dimension_;
    std::size_t value_dimension_;

    // 是否已经通过第一次成功追加确定维度
    bool dimensions_initialized_;

    std::size_t capacity_;
    std::size_t current_length_;
    std::size_t next_token_position_;
};
