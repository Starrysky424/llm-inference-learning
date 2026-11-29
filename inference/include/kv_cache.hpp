
#pragma once

#include <cstddef>
#include <vector>

// KV Cache 压缩统计
struct KVCacheCompressionStats {
    // 压缩前后 Token 数量
    std::size_t tokens_before = 0;
    std::size_t tokens_after  = 0;

    // 压缩前后有效 KV 元素数量
    std::size_t kv_elements_before = 0;
    std::size_t kv_elements_after  = 0;

    // 压缩前后有效数据字节数
    std::size_t effective_bytes_before = 0;
    std::size_t effective_bytes_after  = 0;

    // 压缩前后容器管理的容量估算
    std::size_t allocated_capacity_bytes_before = 0;
    std::size_t allocated_capacity_bytes_after  = 0;

    // 有效数据保留比例
    double retained_ratio = 1.0;

    // 有效数据压缩率
    double compression_ratio = 0.0;
};

class KVCache {
  public:
    explicit KVCache(std::size_t capacity);

    // 追加一个 Token 对应的 K 和 V
    void append(const std::vector<float> & key, const std::vector<float> & value);

    // 根据当前缓存中的索引读取 K/V
    const std::vector<float> & get_key(std::size_t index) const;
    const std::vector<float> & get_value(std::size_t index) const;

    // 根据当前缓存索引获取 Token 的原始逻辑位置
    std::size_t get_token_position(std::size_t index) const;

    // 根据原始逻辑 Token 位置读取 K/V
    const std::vector<float> & get_key_by_token_position(std::size_t token_position) const;

    const std::vector<float> & get_value_by_token_position(std::size_t token_position) const;

    // Recent Window 压缩
    KVCacheCompressionStats compress_recent_window(std::size_t window_size);

    // 获取最大缓存容量
    std::size_t get_capacity() const noexcept;

    // 获取当前已缓存的 Token 数量
    std::size_t get_current_length() const noexcept;

    // 获取下一个 Token 应使用的逻辑位置
    std::size_t get_next_token_position() const noexcept;

  private:
    // 统计有效 KV 元素数量
    std::size_t calculate_effective_kv_elements() const;

    // 统计有效 KV 数据字节数
    std::size_t calculate_effective_bytes() const;

    // 估算容器实际管理的容量字节数
    std::size_t calculate_allocated_capacity_bytes() const;

  private:
    // 每个内部 vector 保存一个 Token 的 K/V 向量
    std::vector<std::vector<float>> key_cache_;
    std::vector<std::vector<float>> value_cache_;

    // 每个缓存索引对应的原始逻辑 Token 位置
    std::vector<std::size_t> token_positions_;

    // 最大缓存容量
    std::size_t capacity_;

    // 当前有效 Token 数量
    std::size_t current_length_;

    // 下一个 Token 应使用的逻辑位置
    std::size_t next_token_position_;
};
