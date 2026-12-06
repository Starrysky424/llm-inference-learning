#include "kv_cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("KVCache size calculation overflow");
    }

    return a + b;
}

std::size_t checked_multiply(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("KVCache size calculation overflow");
    }

    return a * b;
}

}  // namespace

KVCache::KVCache(std::size_t capacity, std::size_t sequence_id) :
    key_dimension_(0),
    value_dimension_(0),
    dimensions_initialized_(false),
    capacity_(capacity),
    current_length_(0),
    sequence_metadata_(sequence_id) {
    if (capacity_ == 0) {
        throw std::invalid_argument("KVCache capacity cannot be zero");
    }

    key_cache_.reserve(capacity_);
    value_cache_.reserve(capacity_);
    token_positions_.reserve(capacity_);
    position_to_slot_.reserve(capacity_);
}

void KVCache::append(const std::vector<float> & key, const std::vector<float> & value) {
    if (current_length_ >= capacity_) {
        throw std::overflow_error("KVCache is full");
    }

    if (key.empty() || value.empty()) {
        throw std::invalid_argument("Key and Value cannot be empty");
    }

    const std::size_t next_position = sequence_metadata_.next_token_position();

    if (next_position == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("KVCache token position overflow");
    }

    if (dimensions_initialized_) {
        if (key.size() != key_dimension_) {
            throw std::invalid_argument("Key dimension mismatch");
        }

        if (value.size() != value_dimension_) {
            throw std::invalid_argument("Value dimension mismatch");
        }
    }

    // 先追加 K。
    key_cache_.push_back(key);

    try {
        // 再追加 V。
        value_cache_.push_back(value);
    } catch (...) {
        key_cache_.pop_back();
        throw;
    }

    try {
        // 记录逻辑位置。
        token_positions_.push_back(next_position);
    } catch (...) {
        value_cache_.pop_back();
        key_cache_.pop_back();
        throw;
    }

    try {
        // 新 Token 所在 Physical Slot 就是当前长度。
        const auto result = position_to_slot_.emplace(next_position, current_length_);

        if (!result.second) {
            throw std::logic_error("Duplicate logical token position");
        }
    } catch (...) {
        token_positions_.pop_back();
        value_cache_.pop_back();
        key_cache_.pop_back();
        throw;
    }

    if (!dimensions_initialized_) {
        key_dimension_          = key.size();
        value_dimension_        = value.size();
        dimensions_initialized_ = true;
    }

    ++current_length_;

    // 所有数据写入成功后才推进逻辑位置。
    sequence_metadata_.advance_next_token_position();
}

const std::vector<float> & KVCache::get_key(std::size_t physical_slot) const {
    if (physical_slot >= current_length_) {
        throw std::out_of_range("Key physical slot out of range");
    }

    return key_cache_[physical_slot];
}

const std::vector<float> & KVCache::get_value(std::size_t physical_slot) const {
    if (physical_slot >= current_length_) {
        throw std::out_of_range("Value physical slot out of range");
    }

    return value_cache_[physical_slot];
}

std::size_t KVCache::get_token_position(std::size_t physical_slot) const {
    if (physical_slot >= current_length_) {
        throw std::out_of_range("Physical slot out of range");
    }

    return token_positions_[physical_slot];
}

std::optional<std::size_t> KVCache::find_physical_slot(std::size_t token_position) const noexcept {
    const auto it = position_to_slot_.find(token_position);

    if (it == position_to_slot_.end()) {
        return std::nullopt;
    }

    return it->second;
}

const std::vector<float> & KVCache::get_key_by_token_position(std::size_t token_position) const {
    const auto slot = find_physical_slot(token_position);

    if (!slot.has_value()) {
        throw std::out_of_range("Token position not found");
    }

    return key_cache_[*slot];
}

const std::vector<float> & KVCache::get_value_by_token_position(std::size_t token_position) const {
    const auto slot = find_physical_slot(token_position);

    if (!slot.has_value()) {
        throw std::out_of_range("Token position not found");
    }

    return value_cache_[*slot];
}

KVCacheCompressionStats KVCache::compress_recent_window(std::size_t window_size) {
    KVCacheCompressionStats stats;

    stats.tokens_before                   = current_length_;
    stats.kv_elements_before              = calculate_effective_kv_elements();
    stats.effective_bytes_before          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_before = calculate_allocated_capacity_bytes();

    const std::size_t target_size  = std::min(window_size, current_length_);
    const std::size_t remove_count = current_length_ - target_size;

    // 先构建新的 Logical Position -> Physical Slot 索引。
    // 如果内存分配失败，原缓存保持不变。
    std::unordered_map<std::size_t, std::size_t> new_position_to_slot;
    new_position_to_slot.reserve(target_size);

    for (std::size_t old_slot = remove_count; old_slot < current_length_; ++old_slot) {
        const std::size_t new_slot = old_slot - remove_count;

        new_position_to_slot.emplace(token_positions_[old_slot], new_slot);
    }

    // 同步压缩 K、V、Logical Position。
    if (remove_count > 0) {
        key_cache_.erase(key_cache_.begin(), key_cache_.begin() + static_cast<std::ptrdiff_t>(remove_count));

        value_cache_.erase(value_cache_.begin(), value_cache_.begin() + static_cast<std::ptrdiff_t>(remove_count));

        token_positions_.erase(token_positions_.begin(),
                               token_positions_.begin() + static_cast<std::ptrdiff_t>(remove_count));
    }

    current_length_ = target_size;

    // 原子性地替换位置索引。
    position_to_slot_.swap(new_position_to_slot);

    // 注意：压缩不改变 next_token_position。
    stats.tokens_after                   = current_length_;
    stats.kv_elements_after              = calculate_effective_kv_elements();
    stats.effective_bytes_after          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_after = calculate_allocated_capacity_bytes();

    if (stats.effective_bytes_before > 0) {
        stats.retained_ratio =
            static_cast<double>(stats.effective_bytes_after) / static_cast<double>(stats.effective_bytes_before);

        stats.compression_ratio = 1.0 - stats.retained_ratio;
    }

    return stats;
}

KVCacheCompressionStats KVCache::retain_tokens(const std::vector<std::size_t> & requested_positions) {
    KVCacheCompressionStats stats;

    stats.tokens_before                   = current_length_;
    stats.kv_elements_before              = calculate_effective_kv_elements();
    stats.effective_bytes_before          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_before = calculate_allocated_capacity_bytes();

    // 检查重复逻辑位置。
    std::unordered_set<std::size_t> requested_set;
    requested_set.reserve(requested_positions.size());

    for (const std::size_t position : requested_positions) {
        if (!requested_set.insert(position).second) {
            throw std::invalid_argument("Duplicate token position");
        }
    }

    // 检查所有请求位置是否存在。
    for (const std::size_t position : requested_set) {
        if (position_to_slot_.find(position) == position_to_slot_.end()) {
            throw std::out_of_range("Requested token position does not exist");
        }
    }

    const std::size_t target_size = requested_set.size();

    // 提前分配所有新容器。
    std::vector<std::vector<float>> new_keys;
    std::vector<std::vector<float>> new_values;
    std::vector<std::size_t>        new_positions;

    std::unordered_map<std::size_t, std::size_t> new_position_to_slot;

    new_keys.reserve(target_size);
    new_values.reserve(target_size);
    new_positions.reserve(target_size);
    new_position_to_slot.reserve(target_size);

    // 第一遍只建立新映射，不移动原始数据。
    // 确保 map 分配失败时原缓存不受影响。
    std::size_t new_slot = 0;

    for (const std::size_t position : token_positions_) {
        if (requested_set.find(position) != requested_set.end()) {
            new_position_to_slot.emplace(position, new_slot);
            ++new_slot;
        }
    }

    // 第二遍按照原始缓存顺序移动 K/V。
    for (std::size_t old_slot = 0; old_slot < current_length_; ++old_slot) {
        const std::size_t position = token_positions_[old_slot];

        if (requested_set.find(position) != requested_set.end()) {
            new_keys.push_back(std::move(key_cache_[old_slot]));
            new_values.push_back(std::move(value_cache_[old_slot]));
            new_positions.push_back(position);
        }
    }

    // 所有新数据构建完成后交换。
    key_cache_.swap(new_keys);
    value_cache_.swap(new_values);
    token_positions_.swap(new_positions);
    position_to_slot_.swap(new_position_to_slot);

    current_length_ = target_size;

    // 不修改 SequenceMetadata 中的下一个逻辑位置。

    stats.tokens_after                   = current_length_;
    stats.kv_elements_after              = calculate_effective_kv_elements();
    stats.effective_bytes_after          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_after = calculate_allocated_capacity_bytes();

    if (stats.effective_bytes_before > 0) {
        stats.retained_ratio =
            static_cast<double>(stats.effective_bytes_after) / static_cast<double>(stats.effective_bytes_before);

        stats.compression_ratio = 1.0 - stats.retained_ratio;
    }

    return stats;
}

std::size_t KVCache::calculate_effective_kv_elements() const {
    std::size_t total = 0;

    for (const auto & key : key_cache_) {
        total = checked_add(total, key.size());
    }

    for (const auto & value : value_cache_) {
        total = checked_add(total, value.size());
    }

    return total;
}

std::size_t KVCache::calculate_effective_bytes() const {
    return checked_multiply(calculate_effective_kv_elements(), sizeof(float));
}

std::size_t KVCache::calculate_allocated_capacity_bytes() const {
    std::size_t total = 0;

    total = checked_add(total, checked_multiply(key_cache_.capacity(), sizeof(std::vector<float>)));

    total = checked_add(total, checked_multiply(value_cache_.capacity(), sizeof(std::vector<float>)));

    total = checked_add(total, checked_multiply(token_positions_.capacity(), sizeof(std::size_t)));

    total = checked_add(total, checked_multiply(position_to_slot_.bucket_count(), sizeof(void *)));

    for (const auto & key : key_cache_) {
        total = checked_add(total, checked_multiply(key.capacity(), sizeof(float)));
    }

    for (const auto & value : value_cache_) {
        total = checked_add(total, checked_multiply(value.capacity(), sizeof(float)));
    }

    return total;
}

std::size_t KVCache::get_capacity() const noexcept {
    return capacity_;
}

std::size_t KVCache::get_current_length() const noexcept {
    return current_length_;
}

std::size_t KVCache::get_next_token_position() const noexcept {
    return sequence_metadata_.next_token_position();
}

const SequenceMetadata & KVCache::sequence_metadata() const noexcept {
    return sequence_metadata_;
}
