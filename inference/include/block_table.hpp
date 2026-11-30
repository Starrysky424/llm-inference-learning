
#pragma once

#include "block_manager.hpp"

#include <cstddef>
#include <optional>
#include <vector>

struct TokenLocation {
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

    // 为当前请求分配一个新的物理 Block。
    bool allocate_next_block();

    // 将一个已经分配的物理 Block 添加到当前请求。
    // 内部会增加该 Block 的引用计数。
    bool append_shared_block(std::size_t physical_block_id);

    std::optional<TokenLocation> map_token(std::size_t token_position) const;

    bool release_all();

    std::size_t block_count() const noexcept;

    const std::vector<std::size_t> & block_ids() const noexcept;

  private:
    // BlockManager 必须比 BlockTable 活得更久。
    BlockManager & manager_;

    // 下标代表逻辑 Block ID。
    // 元素值代表物理 Block ID。
    std::vector<std::size_t> block_table_;
};
