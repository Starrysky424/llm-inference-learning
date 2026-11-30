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

// 排序规则：
// 1. 分数降序
// 2. 分数相同，逻辑位置降序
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

    // K = 0：不保留任何 Token
    if (k_ == 0 || length == 0) {
        return {};
    }

    std::vector<ScoredToken> scored_tokens;
    scored_tokens.reserve(length);

    // 1. 对每个 Token 评分
    for (std::size_t i = 0; i < length; ++i) {
        const std::size_t position = cache.get_token_position(i);

        const std::vector<float> & key = cache.get_key(i);

        const std::vector<float> & value = cache.get_value(i);

        const float score = scorer_->score(position, key, value);

        // 2. 拒绝 NaN 和 Inf
        if (!std::isfinite(score)) {
            throw std::domain_error("TopKPolicy received non-finite score");
        }

        scored_tokens.push_back({ position, score });
    }

    // 3. 按分数和逻辑位置排序
    std::sort(scored_tokens.begin(), scored_tokens.end(), scored_token_better);

    // 4. 严格选择 K 个
    const std::size_t selected_count = std::min(k_, scored_tokens.size());

    scored_tokens.resize(selected_count);

    // 5. 提取逻辑位置
    std::vector<std::size_t> selected_positions;
    selected_positions.reserve(selected_count);

    for (const ScoredToken & token : scored_tokens) {
        selected_positions.push_back(token.token_position);
    }

    // 6. 恢复原始逻辑顺序
    std::sort(selected_positions.begin(), selected_positions.end());

    return selected_positions;
}
