#pragma once

#include "sequence_metadata.hpp"

#include <cstddef>
#include <optional>
#include <unordered_map>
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
    explicit KVCache(std::size_t capacity, std::size_t sequence_id = 0);

    void append(const std::vector<float> & key, const std::vector<float> & value);

    const std::vector<float> & get_key(std::size_t physical_slot) const;
    const std::vector<float> & get_value(std::size_t physical_slot) const;

    // Physical Slot -> Logical Position
    std::size_t get_token_position(std::size_t physical_slot) const;

    // Logical Position -> K/V
    const std::vector<float> & get_key_by_token_position(std::size_t token_position) const;
    const std::vector<float> & get_value_by_token_position(std::size_t token_position) const;

    // Logical Position -> Physical Slot
    //
    // 位置不存在时返回 std::nullopt。
    std::optional<std::size_t> find_physical_slot(std::size_t token_position) const noexcept;

    // Recent Window：保留最近 window_size 个 Token。
    KVCacheCompressionStats compress_recent_window(std::size_t window_size);

    // 按指定逻辑 Token 位置集合保留数据。
    KVCacheCompressionStats retain_tokens(const std::vector<std::size_t> & token_positions);

    std::size_t get_capacity() const noexcept;
    std::size_t get_current_length() const noexcept;
    std::size_t get_next_token_position() const noexcept;

    const SequenceMetadata & sequence_metadata() const noexcept;

  private:
    std::size_t calculate_effective_kv_elements() const;
    std::size_t calculate_effective_bytes() const;
    std::size_t calculate_allocated_capacity_bytes() const;

  private:
    // 当前紧凑存储中的 K/V。
    // vector 下标就是 Physical Slot。
    std::vector<std::vector<float>> key_cache_;
    std::vector<std::vector<float>> value_cache_;

    // 每个 Physical Slot 对应的原始 Logical Position。
    std::vector<std::size_t> token_positions_;

    // Logical Position -> Physical Slot。
    // 通过该索引避免每次按逻辑位置查询都进行 O(n) 线性搜索。
    std::unordered_map<std::size_t, std::size_t> position_to_slot_;

    std::size_t key_dimension_;
    std::size_t value_dimension_;
    bool        dimensions_initialized_;

    std::size_t capacity_;
    std::size_t current_length_;

    // 序列状态的唯一数据源。
    SequenceMetadata sequence_metadata_;
};
