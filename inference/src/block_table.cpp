#include "block_table.hpp"

BlockTable::BlockTable(BlockManager & manager) : manager_(manager) {}

BlockTable::~BlockTable() {
    release_all();
}

bool BlockTable::allocate_next_block() {
    std::size_t physical_block_id = 0;

    if (!manager_.allocate_block(physical_block_id)) {
        return false;
    }

    try {
        block_table_.push_back(physical_block_id);
    } catch (...) {
        manager_.release_block(physical_block_id);
        throw;
    }

    return true;
}

bool BlockTable::append_shared_block(std::size_t physical_block_id) {
    if (!manager_.retain_block(physical_block_id)) {
        return false;
    }

    try {
        block_table_.push_back(physical_block_id);
    } catch (...) {
        manager_.release_block(physical_block_id);
        throw;
    }

    return true;
}

std::optional<PhysicalBlockLocation> BlockTable::map_physical_slot(std::size_t physical_slot) const {
    const std::size_t block_size = manager_.block_size();

    // Physical Slot -> 当前请求内的 Block 下标。
    const std::size_t physical_block_index = physical_slot / block_size;

    // Physical Slot -> Block 内偏移。
    const std::size_t block_offset = physical_slot % block_size;

    if (physical_block_index >= block_table_.size()) {
        return std::nullopt;
    }

    const std::size_t physical_block_id = block_table_[physical_block_index];

    if (!manager_.is_allocated(physical_block_id)) {
        return std::nullopt;
    }

    return PhysicalBlockLocation{ physical_block_id, block_offset };
}

bool BlockTable::release_all() {
    bool all_released = true;

    auto output = block_table_.begin();

    for (auto it = block_table_.begin(); it != block_table_.end(); ++it) {
        if (manager_.release_block(*it)) {
            continue;
        }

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
