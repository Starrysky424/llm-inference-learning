
#include "block_manager.hpp"

#include <limits>
#include <stdexcept>

namespace {

std::size_t validate_block_manager_args(std::size_t total_blocks, std::size_t block_size) {
    if (total_blocks == 0) {
        throw std::invalid_argument("BlockManager total_blocks cannot be zero");
    }

    if (block_size == 0) {
        throw std::invalid_argument("BlockManager block_size cannot be zero");
    }

    return total_blocks;
}

}  // namespace

BlockManager::BlockManager(std::size_t total_blocks, std::size_t block_size) :
    total_blocks_(validate_block_manager_args(total_blocks, block_size)),
    block_size_(block_size),
    ref_counts_(total_blocks_, 0) {
    // 预留全部空闲 Block ID 所需空间。
    // 后续释放 Block 时不会因为 vector 扩容而分配新内存。
    free_blocks_.reserve(total_blocks_);

    for (std::size_t i = 0; i < total_blocks_; ++i) {
        free_blocks_.push_back(i);
    }
}

bool BlockManager::allocate_block(std::size_t & block_id) {
    if (free_blocks_.empty()) {
        return false;
    }

    const std::size_t id = free_blocks_.back();
    free_blocks_.pop_back();

    // 新分配的 Block 由调用方持有一个引用。
    ref_counts_[id] = 1;

    block_id = id;
    return true;
}

bool BlockManager::retain_block(std::size_t block_id) {
    if (block_id >= total_blocks_) {
        return false;
    }

    // 不能引用已经释放的 Block。
    if (ref_counts_[block_id] == 0) {
        return false;
    }

    // 防止引用计数溢出。
    if (ref_counts_[block_id] == std::numeric_limits<std::size_t>::max()) {
        return false;
    }

    ++ref_counts_[block_id];
    return true;
}

bool BlockManager::release_block(std::size_t block_id) {
    if (block_id >= total_blocks_) {
        return false;
    }

    // 防止释放空闲 Block 或重复释放。
    if (ref_counts_[block_id] == 0) {
        return false;
    }

    --ref_counts_[block_id];

    // 还有其他所有者，不能释放物理 Block。
    if (ref_counts_[block_id] != 0) {
        return true;
    }

    // 引用计数归零，物理 Block 回到空闲池。
    // free_blocks_ 已 reserve(total_blocks_)，这里不会扩容。
    free_blocks_.push_back(block_id);

    return true;
}

std::size_t BlockManager::total_blocks() const noexcept {
    return total_blocks_;
}

std::size_t BlockManager::block_size() const noexcept {
    return block_size_;
}

std::size_t BlockManager::free_block_count() const noexcept {
    return free_blocks_.size();
}

std::size_t BlockManager::allocated_block_count() const noexcept {
    return total_blocks_ - free_blocks_.size();
}

bool BlockManager::is_allocated(std::size_t block_id) const noexcept {
    if (block_id >= total_blocks_) {
        return false;
    }

    return ref_counts_[block_id] != 0;
}

std::size_t BlockManager::reference_count(std::size_t block_id) const noexcept {
    if (block_id >= total_blocks_) {
        return 0;
    }

    return ref_counts_[block_id];
}
