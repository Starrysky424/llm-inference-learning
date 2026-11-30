#include "topk_policy.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int passed = 0;
int failed = 0;

void check(bool condition, const std::string & name) {
    if (condition) {
        ++passed;
        std::cout << "[PASS] " << name << '\n';
    } else {
        ++failed;
        std::cout << "[FAIL] " << name << '\n';
    }
}

template <typename Exception, typename Function> void check_throws(Function && function, const std::string & name) {
    try {
        function();
        check(false, name);
    } catch (const Exception &) {
        check(true, name);
    } catch (...) {
        check(false, name + " (wrong exception type)");
    }
}

// 测试用评分器：根据逻辑位置返回预设分数
class FixedScoreScorer : public KVTokenScorer {
  public:
    explicit FixedScoreScorer(std::unordered_map<std::size_t, float> scores) : scores_(std::move(scores)) {}

    float score(std::size_t                token_position,
                const std::vector<float> & key,
                const std::vector<float> & value) const override {
        // 确认评分器拿到的是对应 Token 的 K/V
        if (key.empty() || value.empty()) {
            throw std::runtime_error("Scorer received empty K/V");
        }

        const auto it = scores_.find(token_position);

        if (it == scores_.end()) {
            throw std::out_of_range("Test score not found");
        }

        return it->second;
    }

  private:
    std::unordered_map<std::size_t, float> scores_;
};

// 创建测试缓存。
// K 中保存 position，V 中保存 position + 100。
KVCache make_cache(std::size_t count) {
    KVCache cache(count + 10);

    for (std::size_t i = 0; i < count; ++i) {
        const float position = static_cast<float>(i);

        cache.append({ position, position + 1.0f }, { position + 100.0f, position + 101.0f });
    }

    return cache;
}

std::shared_ptr<const KVTokenScorer> make_scorer(std::unordered_map<std::size_t, float> scores) {
    return std::make_shared<FixedScoreScorer>(std::move(scores));
}

// 1. 基础 Top-K 选择
void test_topk_basic() {
    KVCache cache = make_cache(5);

    TopKPolicy policy(3, make_scorer({
                             { 0, 0.8f },
                             { 1, 0.9f },
                             { 2, 0.9f },
                             { 3, 0.7f },
                             { 4, 0.9f }
    }));

    const auto selected = policy.select_tokens(cache);

    check(selected == std::vector<std::size_t>({ 1, 2, 4 }), "topk_basic_selection");
}

// 2. 并列分数：逻辑位置大的优先
void test_topk_tie_break() {
    KVCache cache = make_cache(4);

    TopKPolicy policy(2, make_scorer({
                             { 0, 0.95f },
                             { 1, 0.6f  },
                             { 2, 0.6f  },
                             { 3, 0.6f  }
    }));

    const auto selected = policy.select_tokens(cache);

    check(selected == std::vector<std::size_t>({ 0, 3 }), "topk_tie_break_by_recent_position");
}

// 3. K 为 0
void test_topk_zero_k() {
    KVCache cache = make_cache(3);

    TopKPolicy policy(0, make_scorer({
                             { 0, 0.1f },
                             { 1, 0.2f },
                             { 2, 0.3f }
    }));

    const auto selected = policy.select_tokens(cache);

    check(selected.empty(), "topk_zero_k_returns_empty");
}

// 4. K 大于候选数量
void test_topk_k_larger_than_candidates() {
    KVCache cache = make_cache(3);

    TopKPolicy policy(10, make_scorer({
                              { 0, 0.1f },
                              { 1, 0.2f },
                              { 2, 0.3f }
    }));

    const auto selected = policy.select_tokens(cache);

    check(selected == std::vector<std::size_t>({ 0, 1, 2 }), "topk_k_larger_than_candidates");
}

// 5. 空缓存
void test_topk_empty_cache() {
    KVCache cache(4);

    TopKPolicy policy(2, make_scorer({}));

    const auto selected = policy.select_tokens(cache);

    check(selected.empty(), "topk_empty_cache");
}

// 6. NaN 分数
void test_topk_nan_score() {
    KVCache cache = make_cache(2);

    TopKPolicy policy(1, make_scorer({
                             { 0, 0.5f                                    },
                             { 1, std::numeric_limits<float>::quiet_NaN() }
    }));

    check_throws<std::domain_error>([&policy, &cache] { policy.select_tokens(cache); }, "topk_reject_nan_score");
}

// 7. 正无穷分数
void test_topk_positive_infinity() {
    KVCache cache = make_cache(2);

    TopKPolicy policy(1, make_scorer({
                             { 0, 0.5f                                   },
                             { 1, std::numeric_limits<float>::infinity() }
    }));

    check_throws<std::domain_error>([&policy, &cache] { policy.select_tokens(cache); },
                                    "topk_reject_positive_infinity");
}

// 8. 负无穷分数
void test_topk_negative_infinity() {
    KVCache cache = make_cache(2);

    TopKPolicy policy(1, make_scorer({
                             { 0, 0.5f                                    },
                             { 1, -std::numeric_limits<float>::infinity() }
    }));

    check_throws<std::domain_error>([&policy, &cache] { policy.select_tokens(cache); },
                                    "topk_reject_negative_infinity");
}

// 9. 空评分器
void test_topk_null_scorer() {
    check_throws<std::invalid_argument>([] { TopKPolicy policy(2, nullptr); }, "topk_reject_null_scorer");
}

// 10. 真正执行 Top-K 压缩
void test_topk_retain_tokens() {
    KVCache cache = make_cache(5);

    TopKPolicy policy(3, make_scorer({
                             { 0, 0.8f },
                             { 1, 0.9f },
                             { 2, 0.9f },
                             { 3, 0.7f },
                             { 4, 0.9f }
    }));

    const auto selected = policy.select_tokens(cache);

    const KVCacheCompressionStats stats = cache.retain_tokens(selected);

    check(cache.get_current_length() == 3, "topk_retain_length");

    check(cache.get_token_position(0) == 1 && cache.get_token_position(1) == 2 && cache.get_token_position(2) == 4,
          "topk_retain_positions");

    // 检查 K/V 配对
    check(cache.get_key(0) == std::vector<float>({ 1.0f, 2.0f }), "topk_retain_key_position_1");

    check(cache.get_value(0) == std::vector<float>({ 101.0f, 102.0f }), "topk_retain_value_position_1");

    check(cache.get_key(2) == std::vector<float>({ 4.0f, 5.0f }), "topk_retain_key_position_4");

    check(cache.get_value(2) == std::vector<float>({ 104.0f, 105.0f }), "topk_retain_value_position_4");

    check(stats.tokens_before == 5 && stats.tokens_after == 3, "topk_retain_statistics");
}

// 11. 选择结果顺序与原始输入顺序无关
void test_topk_retain_preserves_logical_order() {
    KVCache cache = make_cache(4);

    // 故意以乱序传入位置
    cache.retain_tokens({ 3, 1, 2 });

    check(cache.get_token_position(0) == 1 && cache.get_token_position(1) == 2 && cache.get_token_position(2) == 3,
          "retain_tokens_preserves_logical_order");
}

// 12. 重复逻辑位置
void test_retain_duplicate_positions() {
    KVCache cache = make_cache(3);

    check_throws<std::invalid_argument>([&cache] { cache.retain_tokens({ 0, 1, 1 }); },
                                        "retain_tokens_reject_duplicate_positions");

    check(cache.get_current_length() == 3, "duplicate_positions_preserve_cache");
}

// 13. 不存在的逻辑位置
void test_retain_nonexistent_position() {
    KVCache cache = make_cache(3);

    check_throws<std::out_of_range>([&cache] { cache.retain_tokens({ 0, 100 }); },
                                    "retain_tokens_reject_nonexistent_position");

    check(cache.get_current_length() == 3, "nonexistent_position_preserves_cache");
}

// 14. 空集合：清空缓存
void test_retain_empty_set() {
    KVCache cache = make_cache(3);

    const auto stats = cache.retain_tokens({});

    check(cache.get_current_length() == 0, "retain_empty_set_clears_cache");

    check(stats.tokens_before == 3 && stats.tokens_after == 0, "retain_empty_set_statistics");
}

// 15. 连续 Top-K 压缩
void test_topk_repeated_compression() {
    KVCache cache = make_cache(5);

    TopKPolicy first_policy(4, make_scorer({
                                   { 0, 0.1f },
                                   { 1, 0.9f },
                                   { 2, 0.8f },
                                   { 3, 0.7f },
                                   { 4, 0.6f }
    }));

    cache.retain_tokens(first_policy.select_tokens(cache));

    check(cache.get_current_length() == 4, "repeated_topk_first_length");

    TopKPolicy second_policy(2, make_scorer({
                                    { 1, 0.1f },
                                    { 2, 0.8f },
                                    { 3, 0.9f },
                                    { 4, 0.7f }
    }));

    cache.retain_tokens(second_policy.select_tokens(cache));

    check(cache.get_current_length() == 2, "repeated_topk_second_length");

    check(cache.get_token_position(0) == 2 && cache.get_token_position(1) == 3, "repeated_topk_positions");
}

// 16. 压缩后继续追加
void test_topk_append_after_compression() {
    KVCache cache = make_cache(4);

    TopKPolicy policy(2, make_scorer({
                             { 0, 0.1f },
                             { 1, 0.9f },
                             { 2, 0.8f },
                             { 3, 0.7f }
    }));

    cache.retain_tokens(policy.select_tokens(cache));

    check(cache.get_next_token_position() == 4, "topk_next_position_before_append");

    cache.append({ 10.0f, 11.0f }, { 110.0f, 111.0f });

    check(cache.get_current_length() == 3, "topk_append_after_compression_length");

    check(cache.get_token_position(2) == 4, "topk_append_after_compression_position");

    check(cache.get_key(2) == std::vector<float>({ 10.0f, 11.0f }), "topk_append_after_compression_key");

    check(cache.get_value(2) == std::vector<float>({ 110.0f, 111.0f }), "topk_append_after_compression_value");
}

}  // namespace

int main() {
    test_topk_basic();
    test_topk_tie_break();
    test_topk_zero_k();
    test_topk_k_larger_than_candidates();
    test_topk_empty_cache();

    test_topk_nan_score();
    test_topk_positive_infinity();
    test_topk_negative_infinity();
    test_topk_null_scorer();

    test_topk_retain_tokens();
    test_topk_retain_preserves_logical_order();

    test_retain_duplicate_positions();
    test_retain_nonexistent_position();
    test_retain_empty_set();

    test_topk_repeated_compression();
    test_topk_append_after_compression();

    std::cout << "\n============================\n";
    std::cout << "Passed: " << passed << '\n';
    std::cout << "Failed: " << failed << '\n';
    std::cout << "============================\n";

    return failed == 0 ? 0 : 1;
}
