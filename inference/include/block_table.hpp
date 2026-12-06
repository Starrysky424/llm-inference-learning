#pragma once

#include "block_manager.hpp"

#include <cstddef>
#include <optional>
#include <vector>

// Physical Slot 对应的物理 Block 位置。
struct PhysicalBlockLocation {
    std::size_t physical_block_id;
    std::size_t block_offset;
};

class BlockTable {
  public:
    explicit BlockTable(BlockManager & manager);

    BlockTable(const BlockTable &)             = delete;
    BlockTable & operator=(const BlockTable &) = delete;

    BlockTable(BlockTable &&)             = delete;
    BlockTable & operator=(BlockTable &&) = delete;

    ~BlockTable();

    bool allocate_next_block();

    bool append_shared_block(std::size_t physical_block_id);

    // 输入必须是 Physical Slot，而不是 Logical Position。
    std::optional<PhysicalBlockLocation> map_physical_slot(std::size_t physical_slot) const;

    bool release_all();

    std::size_t block_count() const noexcept;

    const std::vector<std::size_t> & block_ids() const noexcept;

  private:
    BlockManager & manager_;

    // 下标代表 Physical Block 在当前请求的槽位顺序。
    // 元素值代表真正的物理 Block ID。
    std::vector<std::size_t> block_table_;
};
