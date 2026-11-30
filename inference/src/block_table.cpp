
#include "block_table.hpp"

BlockTable::BlockTable(BlockManager & manager) : manager_(manager) {}

BlockTable::~BlockTable() {
    release_all();
}

bool BlockTable::allocate_next_block() {
    std::size_t physical_block_id = 0;

    // 新分配的 Block 初始引用计数为 1。
    if (!manager_.allocate_block(physical_block_id)) {
        return false;
    }

    try {
        block_table_.push_back(physical_block_id);
    } catch (...) {
        // BlockTable 插入失败，归还刚才获得的引用。
        manager_.release_block(physical_block_id);
        throw;
    }

    return true;
}

bool BlockTable::append_shared_block(std::size_t physical_block_id) {
    // 先增加引用计数，确保 Block 在添加期间不会被释放。
    if (!manager_.retain_block(physical_block_id)) {
        return false;
    }

    try {
        block_table_.push_back(physical_block_id);
    } catch (...) {
        // 插入失败，回滚刚才增加的引用。
        manager_.release_block(physical_block_id);
        throw;
    }

    return true;
}

std::optional<TokenLocation> BlockTable::map_token(std::size_t token_position) const {
    const std::size_t block_size = manager_.block_size();

    const std::size_t logical_block_id = token_position / block_size;

    const std::size_t block_offset = token_position % block_size;

    if (logical_block_id >= block_table_.size()) {
        return std::nullopt;
    }

    const std::size_t physical_block_id = block_table_[logical_block_id];

    // 防御性检查，避免返回已经失效的映射。
    if (!manager_.is_allocated(physical_block_id)) {
        return std::nullopt;
    }

    return TokenLocation{ physical_block_id, block_offset };
}

bool BlockTable::release_all() {
    bool all_released = true;

    auto output = block_table_.begin();

    for (auto it = block_table_.begin(); it != block_table_.end(); ++it) {
        if (manager_.release_block(*it)) {
            continue;
        }

        // 释放失败的 Block 保留在 BlockTable 中。
        *output++    = *it;
        all_released = false;
    }

    block_table_.erase(output, block_table_.end());

    return all_released;
}

std::size_t BlockTable::block_count() const noexcept {
    return block_table_.size();
}

const std::vector<std::size_t> & BlockTable::block_ids() const noexcept {
    return block_table_;
}
