#pragma once

#include <cstddef>

// 每个推理序列独有的运行状态。
// 当前由 KVCache 持有，避免 next_token_position 出现两份权威数据。
class SequenceMetadata {
  public:
    explicit SequenceMetadata(std::size_t sequence_id = 0) noexcept :
        sequence_id_(sequence_id),
        next_token_position_(0) {}

    std::size_t sequence_id() const noexcept { return sequence_id_; }

    std::size_t next_token_position() const noexcept { return next_token_position_; }

  private:
    friend class KVCache;

    // 只允许 KVCache 在成功追加 Token 后推进逻辑位置。
    void advance_next_token_position() noexcept { ++next_token_position_; }

    std::size_t sequence_id_;
    std::size_t next_token_position_;
};
