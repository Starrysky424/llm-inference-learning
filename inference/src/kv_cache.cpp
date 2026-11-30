#include "kv_cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// 防止统计字节数时发生整数溢出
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

KVCache::KVCache(std::size_t capacity) :
    key_dimension_(0),
    value_dimension_(0),
    dimensions_initialized_(false),
    capacity_(capacity),
    current_length_(0),
    next_token_position_(0) {
    if (capacity_ == 0) {
        throw std::invalid_argument("KVCache capacity cannot be zero");
    }

    key_cache_.reserve(capacity_);
    value_cache_.reserve(capacity_);
    token_positions_.reserve(capacity_);
}

void KVCache::append(const std::vector<float> & key, const std::vector<float> & value) {
    // 1. 检查容量
    if (current_length_ >= capacity_) {
        throw std::overflow_error("KVCache is full");
    }

    // 2. 检查 K/V 是否为空
    if (key.empty() || value.empty()) {
        throw std::invalid_argument("Key and Value cannot be empty");
    }

    // 3. 检查逻辑位置是否会溢出
    if (next_token_position_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("KVCache token position overflow");
    }

    // 4. 检查 K/V 维度
    if (dimensions_initialized_) {
        if (key.size() != key_dimension_) {
            throw std::invalid_argument("Key dimension mismatch");
        }

        if (value.size() != value_dimension_) {
            throw std::invalid_argument("Value dimension mismatch");
        }
    }

    // 5. 追加 K
    key_cache_.push_back(key);

    // 6. 追加 V，失败时回滚 K
    try {
        value_cache_.push_back(value);
    } catch (...) {
        key_cache_.pop_back();
        throw;
    }

    // 7. 追加 Token 逻辑位置
    try {
        token_positions_.push_back(next_token_position_);
    } catch (...) {
        value_cache_.pop_back();
        key_cache_.pop_back();
        throw;
    }

    // 8. 三部分全部成功后，第一次追加才确定维度
    if (!dimensions_initialized_) {
        key_dimension_          = key.size();
        value_dimension_        = value.size();
        dimensions_initialized_ = true;
    }

    // 9. 更新状态
    ++current_length_;
    ++next_token_position_;
}

const std::vector<float> & KVCache::get_key(std::size_t index) const {
    if (index >= current_length_) {
        throw std::out_of_range("Key index out of range");
    }

    return key_cache_[index];
}

const std::vector<float> & KVCache::get_value(std::size_t index) const {
    if (index >= current_length_) {
        throw std::out_of_range("Value index out of range");
    }

    return value_cache_[index];
}

std::size_t KVCache::get_token_position(std::size_t index) const {
    if (index >= current_length_) {
        throw std::out_of_range("Token index out of range");
    }

    return token_positions_[index];
}

const std::vector<float> & KVCache::get_key_by_token_position(std::size_t token_position) const {
    const auto it = std::find(token_positions_.begin(), token_positions_.end(), token_position);

    if (it == token_positions_.end()) {
        throw std::out_of_range("Token position not found");
    }

    const std::size_t index = static_cast<std::size_t>(std::distance(token_positions_.begin(), it));

    return key_cache_[index];
}

const std::vector<float> & KVCache::get_value_by_token_position(std::size_t token_position) const {
    const auto it = std::find(token_positions_.begin(), token_positions_.end(), token_position);

    if (it == token_positions_.end()) {
        throw std::out_of_range("Token position not found");
    }

    const std::size_t index = static_cast<std::size_t>(std::distance(token_positions_.begin(), it));

    return value_cache_[index];
}

KVCacheCompressionStats KVCache::compress_recent_window(std::size_t window_size) {
    KVCacheCompressionStats stats;

    // 1. 记录压缩前统计信息
    stats.tokens_before                   = current_length_;
    stats.kv_elements_before              = calculate_effective_kv_elements();
    stats.effective_bytes_before          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_before = calculate_allocated_capacity_bytes();

    // 2. 计算需要保留的 Token 数量
    const std::size_t target_size = std::min(window_size, current_length_);

    const std::size_t remove_count = current_length_ - target_size;

    // 3. 同步删除 K、V 和 Token 位置
    if (remove_count > 0) {
        key_cache_.erase(key_cache_.begin(), key_cache_.begin() + remove_count);

        value_cache_.erase(value_cache_.begin(), value_cache_.begin() + remove_count);

        token_positions_.erase(token_positions_.begin(), token_positions_.begin() + remove_count);

        current_length_ = target_size;
    }

    // next_token_position_ 不修改。
    // 维度信息也不修改。

    // 4. 记录压缩后统计信息
    stats.tokens_after                   = current_length_;
    stats.kv_elements_after              = calculate_effective_kv_elements();
    stats.effective_bytes_after          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_after = calculate_allocated_capacity_bytes();

    // 5. 计算保留比例和删除比例
    if (stats.effective_bytes_before > 0) {
        stats.retained_ratio =
            static_cast<double>(stats.effective_bytes_after) / static_cast<double>(stats.effective_bytes_before);

        stats.compression_ratio = 1.0 - stats.retained_ratio;
    }

    return stats;
}

KVCacheCompressionStats KVCache::retain_tokens(const std::vector<std::size_t> & requested_positions) {
    KVCacheCompressionStats stats;

    // 1. 记录压缩前统计信息
    stats.tokens_before                   = current_length_;
    stats.kv_elements_before              = calculate_effective_kv_elements();
    stats.effective_bytes_before          = calculate_effective_bytes();
    stats.allocated_capacity_bytes_before = calculate_allocated_capacity_bytes();

    // 2. 检查请求位置集合
    std::unordered_set<std::size_t> requested_set;
    requested_set.reserve(requested_positions.size());

    for (const std::size_t position : requested_positions) {
        const auto result = requested_set.insert(position);

        if (!result.second) {
            throw std::invalid_argument("Duplicate token position");
        }
    }

    // 3. 检查所有请求的位置是否存在
    std::size_t found_count = 0;

    for (const std::size_t position : token_positions_) {
        if (requested_set.find(position) != requested_set.end()) {
            ++found_count;
        }
    }

    if (found_count != requested_set.size()) {
        throw std::out_of_range("Requested token position does not exist");
    }

    // 4. 提前分配新容器
    //
    // 在移动原始 K/V 数据之前完成内存分配。
    // 这样 reserve 失败时，原缓存不会被修改。
    std::vector<std::vector<float>> new_keys;
    std::vector<std::vector<float>> new_values;
    std::vector<std::size_t>        new_positions;

    const std::size_t target_size = requested_set.size();

    new_keys.reserve(target_size);
    new_values.reserve(target_size);
    new_positions.reserve(target_size);

    // 5. 按原始缓存顺序保留数据
    //
    // 不按照 requested_positions 的输入顺序排列。
    // 这样可以保持 Token 的逻辑时间顺序。
    for (std::size_t i = 0; i < current_length_; ++i) {
        const std::size_t position = token_positions_[i];

        if (requested_set.find(position) != requested_set.end()) {
            new_keys.push_back(std::move(key_cache_[i]));
            new_values.push_back(std::move(value_cache_[i]));
            new_positions.push_back(position);
        }
    }

    // 6. 交换容器
    key_cache_.swap(new_keys);
    value_cache_.swap(new_values);
    token_positions_.swap(new_positions);

    current_length_ = target_size;

    // next_token_position_ 不修改。
    // K/V 维度信息不修改。

    // 7. 记录压缩后统计信息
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

    // 外层 vector 中 vector 对象的容量
    total = checked_add(total, checked_multiply(key_cache_.capacity(), sizeof(std::vector<float>)));

    total = checked_add(total, checked_multiply(value_cache_.capacity(), sizeof(std::vector<float>)));

    // Token 位置数组容量
    total = checked_add(total, checked_multiply(token_positions_.capacity(), sizeof(std::size_t)));

    // 内层 K/V vector 的容量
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
    return next_token_position_;
}
