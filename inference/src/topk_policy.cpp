
#include "topk_policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

struct ScoredToken {
    std::size_t token_position;
    float       score;
};

// Top-K 比较规则：
// 1. 分数越高，优先级越高
// 2. 分数相同时，逻辑位置越大，优先级越高
//
// 该比较器同时用于 nth_element，保证并列分数时的选择结果稳定一致。
bool scored_token_better(const ScoredToken & lhs, const ScoredToken & rhs) {
    if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
    }

    return lhs.token_position > rhs.token_position;
}

}  // namespace

TopKPolicy::TopKPolicy(std::size_t k, std::shared_ptr<const KVTokenScorer> scorer) : k_(k), scorer_(std::move(scorer)) {
    if (!scorer_) {
        throw std::invalid_argument("TopKPolicy scorer cannot be null");
    }
}

std::vector<std::size_t> TopKPolicy::select_tokens(const KVCache & cache) const {
    const std::size_t length = cache.get_current_length();

    // K = 0 或缓存为空：不保留任何 Token
    if (k_ == 0 || length == 0) {
        return {};
    }

    std::vector<ScoredToken> scored_tokens;
    scored_tokens.reserve(length);

    // 1. 对所有 Token 评分
    for (std::size_t i = 0; i < length; ++i) {
        const std::size_t position = cache.get_token_position(i);

        const std::vector<float> & key   = cache.get_key(i);
        const std::vector<float> & value = cache.get_value(i);

        const float score = scorer_->score(position, key, value);

        // 2. 拒绝 NaN 和 Inf
        if (!std::isfinite(score)) {
            throw std::domain_error("TopKPolicy received non-finite score");
        }

        scored_tokens.push_back({ position, score });
    }

    // 3. 计算实际需要保留的 Token 数量
    const std::size_t selected_count = std::min(k_, scored_tokens.size());

    // 4. 使用 nth_element 筛选 Top-K
    //
    // nth_element 只保证：
    //   [begin, begin + selected_count) 中包含优先级最高的 selected_count 个元素
    //
    // 不保证这部分元素内部有序。
    //
    // 当 selected_count == size 时，所有 Token 都需要保留，
    // 无须执行 nth_element。
    if (selected_count < scored_tokens.size()) {
        std::nth_element(scored_tokens.begin(), scored_tokens.begin() + selected_count, scored_tokens.end(),
                         scored_token_better);
    }

    // 5. 提取 Top-K 的逻辑 Token 位置
    std::vector<std::size_t> selected_positions;
    selected_positions.reserve(selected_count);

    for (std::size_t i = 0; i < selected_count; ++i) {
        selected_positions.push_back(scored_tokens[i].token_position);
    }

    // 6. 恢复逻辑位置升序
    //
    // Top-K 的评分顺序不等于 KV Cache 的逻辑顺序。
    // KVCache::retain_tokens 需要按照逻辑位置保留 K/V 数据。
    std::sort(selected_positions.begin(), selected_positions.end());

    return selected_positions;
}
