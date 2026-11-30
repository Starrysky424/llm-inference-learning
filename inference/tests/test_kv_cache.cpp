
#include "kv_cache.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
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

bool nearly_equal(double a, double b) {
    return std::fabs(a - b) < 1e-5;
}

// ============================================================
// 一、原有基础测试
// ============================================================

// 1. 构造函数测试
void test_constructor() {
    KVCache cache(4);

    check(cache.get_capacity() == 4, "test_constructor_capacity");
    check(cache.get_current_length() == 0, "test_constructor_initial_length");
    check(cache.get_next_token_position() == 0, "test_constructor_next_position");
}

// 2. 容量为 0
void test_zero_capacity() {
    check_throws<std::invalid_argument>([] { KVCache cache(0); }, "test_zero_capacity");
}

// 3. 正常追加 K/V
void test_append() {
    KVCache cache(4);

    std::vector<float> key   = { 1.0f, 2.0f, 3.0f };
    std::vector<float> value = { 4.0f, 5.0f, 6.0f };

    cache.append(key, value);

    check(cache.get_current_length() == 1, "test_append_length");
    check(cache.get_key(0) == key, "test_append_key");
    check(cache.get_value(0) == value, "test_append_value");
    check(cache.get_token_position(0) == 0, "test_append_token_position");
    check(cache.get_next_token_position() == 1, "test_append_next_position");
}

// 4. 追加多个 Token
void test_append_multiple() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });
    cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f });
    cache.append({ 9.0f, 10.0f }, { 11.0f, 12.0f });

    check(cache.get_current_length() == 3, "test_append_multiple_length");

    check(cache.get_key(1) == std::vector<float>({ 5.0f, 6.0f }), "test_append_multiple_key");

    check(cache.get_value(2) == std::vector<float>({ 11.0f, 12.0f }), "test_append_multiple_value");
}

// 5. 读取不存在的位置
void test_out_of_range() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });

    check_throws<std::out_of_range>([&cache] { cache.get_key(1); }, "test_get_key_out_of_range");

    check_throws<std::out_of_range>([&cache] { cache.get_value(1); }, "test_get_value_out_of_range");

    check_throws<std::out_of_range>([&cache] { cache.get_token_position(1); }, "test_get_token_position_out_of_range");
}

// 6. 缓存满后继续追加
void test_cache_overflow() {
    KVCache cache(2);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });
    cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f });

    check(cache.get_current_length() == 2, "test_cache_full");

    check_throws<std::overflow_error>([&cache] { cache.append({ 9.0f, 10.0f }, { 11.0f, 12.0f }); },
                                      "test_cache_overflow");

    check(cache.get_key(0) == std::vector<float>({ 1.0f, 2.0f }), "test_overflow_preserves_old_key");

    check(cache.get_value(1) == std::vector<float>({ 7.0f, 8.0f }), "test_overflow_preserves_old_value");

    check(cache.get_current_length() == 2, "test_overflow_preserves_length");
    check(cache.get_next_token_position() == 2, "test_overflow_preserves_next_position");
}

// 7. 空 K/V 输入
void test_empty_input() {
    KVCache cache(4);

    check_throws<std::invalid_argument>([&cache] { cache.append({}, { 1.0f, 2.0f }); }, "test_empty_key");

    check_throws<std::invalid_argument>([&cache] { cache.append({ 1.0f, 2.0f }, {}); }, "test_empty_value");

    check(cache.get_current_length() == 0, "test_empty_input_preserves_length");
    check(cache.get_next_token_position() == 0, "test_empty_input_preserves_next_position");
}

// 8. K 维度不一致
void test_key_dimension_mismatch() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });

    check_throws<std::invalid_argument>([&cache] { cache.append({ 5.0f, 6.0f, 7.0f }, { 8.0f, 9.0f }); },
                                        "test_key_dimension_mismatch");

    // 异常发生后，原有缓存状态必须完整保持。
    check(cache.get_current_length() == 1, "test_key_mismatch_preserves_length");

    check(cache.get_key(0) == std::vector<float>({ 1.0f, 2.0f }), "test_key_mismatch_preserves_old_key");

    check(cache.get_value(0) == std::vector<float>({ 3.0f, 4.0f }), "test_key_mismatch_preserves_old_value");

    check(cache.get_token_position(0) == 0, "test_key_mismatch_preserves_position");
    check(cache.get_next_token_position() == 1, "test_key_mismatch_preserves_next_position");
}

// 9. V 维度不一致
void test_value_dimension_mismatch() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });

    check_throws<std::invalid_argument>([&cache] { cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f, 9.0f }); },
                                        "test_value_dimension_mismatch");

    check(cache.get_current_length() == 1, "test_value_mismatch_preserves_length");

    check(cache.get_key(0) == std::vector<float>({ 1.0f, 2.0f }), "test_value_mismatch_preserves_old_key");

    check(cache.get_value(0) == std::vector<float>({ 3.0f, 4.0f }), "test_value_mismatch_preserves_old_value");

    check(cache.get_token_position(0) == 0, "test_value_mismatch_preserves_position");
    check(cache.get_next_token_position() == 1, "test_value_mismatch_preserves_next_position");
}

// ============================================================
// 二、Recent Window 专项测试
// ============================================================

// 10. 正常压缩：保留最近 W 个 Token
void test_recent_window_basic() {
    KVCache cache(8);

    cache.append({ 1.0f, 2.0f }, { 11.0f, 12.0f });
    cache.append({ 3.0f, 4.0f }, { 13.0f, 14.0f });
    cache.append({ 5.0f, 6.0f }, { 15.0f, 16.0f });
    cache.append({ 7.0f, 8.0f }, { 17.0f, 18.0f });
    cache.append({ 9.0f, 10.0f }, { 19.0f, 20.0f });

    KVCacheCompressionStats stats = cache.compress_recent_window(2);

    check(cache.get_current_length() == 2, "recent_window_length");

    // 保留的应该是原始逻辑位置 3、4。
    check(cache.get_token_position(0) == 3, "recent_window_first_position");
    check(cache.get_token_position(1) == 4, "recent_window_second_position");

    // 检查完整 K/V 配对。
    check(cache.get_key(0) == std::vector<float>({ 7.0f, 8.0f }), "recent_window_first_key");

    check(cache.get_value(0) == std::vector<float>({ 17.0f, 18.0f }), "recent_window_first_value");

    check(cache.get_key(1) == std::vector<float>({ 9.0f, 10.0f }), "recent_window_second_key");

    check(cache.get_value(1) == std::vector<float>({ 19.0f, 20.0f }), "recent_window_second_value");

    check(stats.tokens_before == 5, "recent_window_stats_tokens_before");
    check(stats.tokens_after == 2, "recent_window_stats_tokens_after");
}

// 11. 根据原始逻辑位置读取 K/V
void test_recent_window_position_lookup() {
    KVCache cache(6);

    cache.append({ 1.0f, 2.0f }, { 11.0f, 12.0f });
    cache.append({ 3.0f, 4.0f }, { 13.0f, 14.0f });
    cache.append({ 5.0f, 6.0f }, { 15.0f, 16.0f });
    cache.append({ 7.0f, 8.0f }, { 17.0f, 18.0f });

    cache.compress_recent_window(2);

    check(cache.get_key_by_token_position(2) == std::vector<float>({ 5.0f, 6.0f }), "position_lookup_key");

    check(cache.get_value_by_token_position(3) == std::vector<float>({ 17.0f, 18.0f }), "position_lookup_value");

    check_throws<std::out_of_range>([&cache] { cache.get_key_by_token_position(0); }, "position_lookup_removed_token");

    check_throws<std::out_of_range>([&cache] { cache.get_value_by_token_position(100); },
                                    "position_lookup_nonexistent_token");
}

// 12. Window 大于当前缓存长度
void test_recent_window_larger_than_length() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });
    cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f });

    KVCacheCompressionStats stats = cache.compress_recent_window(10);

    check(cache.get_current_length() == 2, "window_larger_than_length_keeps_all");

    check(cache.get_token_position(0) == 0, "window_larger_keeps_position_0");
    check(cache.get_token_position(1) == 1, "window_larger_keeps_position_1");

    check(stats.tokens_before == 2, "window_larger_stats_before");
    check(stats.tokens_after == 2, "window_larger_stats_after");

    check(nearly_equal(stats.retained_ratio, 1.0), "window_larger_retained_ratio");
    check(nearly_equal(stats.compression_ratio, 0.0), "window_larger_compression_ratio");
}

// 13. Window 为 0：清空缓存
void test_recent_window_zero() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });
    cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f });

    KVCacheCompressionStats stats = cache.compress_recent_window(0);

    check(cache.get_current_length() == 0, "window_zero_clears_cache");

    check(stats.tokens_before == 2, "window_zero_stats_before");
    check(stats.tokens_after == 0, "window_zero_stats_after");

    check(stats.kv_elements_after == 0, "window_zero_elements_after");
    check(stats.effective_bytes_after == 0, "window_zero_bytes_after");

    check(nearly_equal(stats.retained_ratio, 0.0), "window_zero_retained_ratio");
    check(nearly_equal(stats.compression_ratio, 1.0), "window_zero_compression_ratio");

    check(cache.get_next_token_position() == 2, "window_zero_preserves_next_position");
}

// 14. 空缓存执行压缩
void test_recent_window_empty_cache() {
    KVCache cache(4);

    KVCacheCompressionStats stats = cache.compress_recent_window(2);

    check(cache.get_current_length() == 0, "empty_cache_compression_length");

    check(stats.tokens_before == 0, "empty_cache_stats_tokens_before");
    check(stats.tokens_after == 0, "empty_cache_stats_tokens_after");

    check(stats.kv_elements_before == 0, "empty_cache_stats_elements_before");
    check(stats.kv_elements_after == 0, "empty_cache_stats_elements_after");

    check(stats.effective_bytes_before == 0, "empty_cache_stats_bytes_before");
    check(stats.effective_bytes_after == 0, "empty_cache_stats_bytes_after");

    // 空缓存没有有效数据，当前实现保留默认比例。
    check(nearly_equal(stats.retained_ratio, 1.0), "empty_cache_retained_ratio");
    check(nearly_equal(stats.compression_ratio, 0.0), "empty_cache_compression_ratio");
}

// 15. 连续执行多次压缩
void test_recent_window_repeated_compression() {
    KVCache cache(8);

    for (int i = 0; i < 6; ++i) {
        cache.append({ static_cast<float>(i), static_cast<float>(i + 1) },
                     { static_cast<float>(i + 10), static_cast<float>(i + 11) });
    }

    cache.compress_recent_window(4);

    check(cache.get_current_length() == 4, "repeated_compression_first_length");
    check(cache.get_token_position(0) == 2, "repeated_compression_first_position");

    cache.compress_recent_window(2);

    check(cache.get_current_length() == 2, "repeated_compression_second_length");

    check(cache.get_token_position(0) == 4, "repeated_compression_second_position_0");
    check(cache.get_token_position(1) == 5, "repeated_compression_second_position_1");

    // 连续压缩后再次检查 K/V 配对。
    check(cache.get_key(0) == std::vector<float>({ 4.0f, 5.0f }), "repeated_compression_key_0");

    check(cache.get_value(0) == std::vector<float>({ 14.0f, 15.0f }), "repeated_compression_value_0");

    check(cache.get_key(1) == std::vector<float>({ 5.0f, 6.0f }), "repeated_compression_key_1");

    check(cache.get_value(1) == std::vector<float>({ 15.0f, 16.0f }), "repeated_compression_value_1");
}

// 16. 压缩后继续追加，逻辑位置不能回退
void test_append_after_compression() {
    KVCache cache(5);

    cache.append({ 1.0f, 2.0f }, { 11.0f, 12.0f });
    cache.append({ 3.0f, 4.0f }, { 13.0f, 14.0f });
    cache.append({ 5.0f, 6.0f }, { 15.0f, 16.0f });
    cache.append({ 7.0f, 8.0f }, { 17.0f, 18.0f });

    cache.compress_recent_window(2);

    check(cache.get_next_token_position() == 4, "append_after_compression_next_position_before");

    cache.append({ 9.0f, 10.0f }, { 19.0f, 20.0f });

    check(cache.get_current_length() == 3, "append_after_compression_length");

    check(cache.get_token_position(2) == 4, "append_after_compression_new_position");

    check(cache.get_next_token_position() == 5, "append_after_compression_next_position_after");

    check(cache.get_key(2) == std::vector<float>({ 9.0f, 10.0f }), "append_after_compression_key");

    check(cache.get_value(2) == std::vector<float>({ 19.0f, 20.0f }), "append_after_compression_value");
}

// 17. 压缩统计：元素数量、有效字节、保留比例和分配容量
void test_recent_window_statistics() {
    KVCache cache(8);

    // 每个 Token：2 个 K 元素 + 2 个 V 元素。
    for (int i = 0; i < 3; ++i) {
        cache.append({ static_cast<float>(i), static_cast<float>(i + 1) },
                     { static_cast<float>(i + 2), static_cast<float>(i + 3) });
    }

    KVCacheCompressionStats stats = cache.compress_recent_window(2);

    // 压缩前：3 * (2 + 2) = 12 个 float。
    check(stats.kv_elements_before == 12, "stats_kv_elements_before");

    // 压缩后：2 * (2 + 2) = 8 个 float。
    check(stats.kv_elements_after == 8, "stats_kv_elements_after");

    check(stats.effective_bytes_before == 12 * sizeof(float), "stats_effective_bytes_before");

    check(stats.effective_bytes_after == 8 * sizeof(float), "stats_effective_bytes_after");

    check(nearly_equal(stats.retained_ratio, 2.0 / 3.0), "stats_retained_ratio");

    check(nearly_equal(stats.compression_ratio, 1.0 / 3.0), "stats_compression_ratio");

    // 分配容量统计应当有合理的非零值。
    check(stats.allocated_capacity_bytes_before > 0, "stats_allocated_before");

    check(stats.allocated_capacity_bytes_after > 0, "stats_allocated_after");

    // 当前实现的分配容量估算应覆盖有效数据字节数。
    check(stats.allocated_capacity_bytes_before >= stats.effective_bytes_before, "stats_allocated_before_ge_effective");

    check(stats.allocated_capacity_bytes_after >= stats.effective_bytes_after, "stats_allocated_after_ge_effective");
}

// 18. 压缩到空后，KVCache 仍然保持原来的 K/V 维度约束
void test_dimension_consistency_after_clear() {
    KVCache cache(4);

    cache.append({ 1.0f, 2.0f }, { 3.0f, 4.0f });

    cache.compress_recent_window(0);

    check(cache.get_current_length() == 0, "dimension_after_clear_cache_empty");

    // 缓存第一次追加时确定的 K/V 维度应该持续有效。
    // 即使缓存清空，也不应该允许改变维度。
    check_throws<std::invalid_argument>([&cache] { cache.append({ 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f }); },
                                        "dimension_after_clear_should_reject_mismatch");

    check(cache.get_current_length() == 0, "dimension_after_clear_preserves_length");
    check(cache.get_next_token_position() == 1, "dimension_after_clear_preserves_next_position");

    // 原始维度仍然可用，应该允许继续追加正确维度的数据。
    cache.append({ 5.0f, 6.0f }, { 7.0f, 8.0f });

    check(cache.get_current_length() == 1, "dimension_after_clear_valid_append_length");
    check(cache.get_token_position(0) == 1, "dimension_after_clear_valid_append_position");

    check(cache.get_key(0) == std::vector<float>({ 5.0f, 6.0f }), "dimension_after_clear_valid_append_key");

    check(cache.get_value(0) == std::vector<float>({ 7.0f, 8.0f }), "dimension_after_clear_valid_append_value");
}

}  // namespace

int main() {
    // 原有基础测试
    test_constructor();
    test_zero_capacity();
    test_append();
    test_append_multiple();
    test_out_of_range();
    test_cache_overflow();
    test_empty_input();
    test_key_dimension_mismatch();
    test_value_dimension_mismatch();

    // Recent Window 专项测试
    test_recent_window_basic();
    test_recent_window_position_lookup();
    test_recent_window_larger_than_length();
    test_recent_window_zero();
    test_recent_window_empty_cache();
    test_recent_window_repeated_compression();
    test_append_after_compression();
    test_recent_window_statistics();
    test_dimension_consistency_after_clear();

    std::cout << "\n============================\n";
    std::cout << "Passed: " << passed << '\n';
    std::cout << "Failed: " << failed << '\n';
    std::cout << "============================\n";

    return failed == 0 ? 0 : 1;
}
