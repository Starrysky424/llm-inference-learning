
#pragma once

#include <cstddef>
#include <vector>

class BlockTable;

class BlockManager {
  public:
    // total_blocks：物理 Block 总数
    // block_size：每个 Block 可以容纳的 Token 数量
    // 两个参数都必须大于 0
    BlockManager(std::size_t total_blocks, std::size_t block_size);

    BlockManager(const BlockManager &)             = delete;
    BlockManager & operator=(const BlockManager &) = delete;

    // 分配一个物理 Block。
    // 成功后初始引用计数为 1。
    bool allocate_block(std::size_t & block_id);

    // 增加一个已分配 Block 的引用计数。
    // 非法 ID、未分配 Block 或引用计数溢出时返回 false。
    bool retain_block(std::size_t block_id);

    // 释放一个引用，而不是无条件释放物理 Block。
    // 引用计数归零时，物理 Block 才真正回到空闲池。
    bool release_block(std::size_t block_id);

    std::size_t total_blocks() const noexcept;
    std::size_t block_size() const noexcept;
    std::size_t free_block_count() const noexcept;
    std::size_t allocated_block_count() const noexcept;

    // 非法 ID 返回 false。
    bool is_allocated(std::size_t block_id) const noexcept;

    // 非法 ID 返回 0。
    std::size_t reference_count(std::size_t block_id) const noexcept;

  private:
    friend class BlockTable;

    std::size_t total_blocks_;
    std::size_t block_size_;

    // 空闲物理 Block ID。
    std::vector<std::size_t> free_blocks_;

    // ref_counts_[id] 表示物理 Block 当前被引用的次数。
    // 0 表示空闲，非 0 表示已分配。
    std::vector<std::size_t> ref_counts_;
};
