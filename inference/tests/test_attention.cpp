
#include "attention.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

bool close(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) < eps;
}

void test_basic_attention() {
    Tensor Q({ 1, 2 });

    Q.at({ 0, 0 }) = 1.0f;
    Q.at({ 0, 1 }) = 0.0f;

    Tensor K({ 2, 2 });

    K.at({ 0, 0 }) = 1.0f;
    K.at({ 0, 1 }) = 0.0f;

    K.at({ 1, 0 }) = 0.0f;
    K.at({ 1, 1 }) = 1.0f;

    Tensor V({ 2, 2 });

    V.at({ 0, 0 }) = 10.0f;
    V.at({ 0, 1 }) = 0.0f;

    V.at({ 1, 0 }) = 0.0f;
    V.at({ 1, 1 }) = 20.0f;

    Tensor output = attention(Q, K, V, { 1 }, { 0, 1 }, { 1, 1 });

    if (output.shape() != std::vector<std::size_t>{ 1, 2 }) {
        throw std::runtime_error("Basic attention shape failed");
    }

    if (!close(output.at({ 0, 0 }), 6.6976f) || !close(output.at({ 0, 1 }), 6.6048f)) {
        throw std::runtime_error("Basic attention value failed");
    }

    std::cout << "test_basic_attention passed\n";
}

void test_numerical_stability() {
    Tensor Q({ 1, 2 });

    Q.at({ 0, 0 }) = 1000.0f;
    Q.at({ 0, 1 }) = 0.0f;

    Tensor K({ 2, 2 });

    K.at({ 0, 0 }) = 1000.0f;
    K.at({ 0, 1 }) = 0.0f;

    K.at({ 1, 0 }) = 0.0f;
    K.at({ 1, 1 }) = 0.0f;

    Tensor V({ 2, 2 });

    V.at({ 0, 0 }) = 7.0f;
    V.at({ 0, 1 }) = 11.0f;

    V.at({ 1, 0 }) = 13.0f;
    V.at({ 1, 1 }) = 17.0f;

    Tensor output = attention(Q, K, V, { 1 }, { 0, 1 }, { 1, 1 });

    if (!close(output.at({ 0, 0 }), 7.0f) || !close(output.at({ 0, 1 }), 11.0f)) {
        throw std::runtime_error("Numerical stability test failed");
    }

    std::cout << "test_numerical_stability passed\n";
}

void test_nontrivial_shape() {
    Tensor Q({ 2, 3 });
    Tensor K({ 4, 3 });
    Tensor V({ 4, 5 });

    Tensor output = attention(Q, K, V, { 3, 4 }, { 0, 1, 2, 3 }, { 1, 1, 1, 1 });

    if (output.shape() != std::vector<std::size_t>{ 2, 5 }) {
        throw std::runtime_error("Nontrivial shape test failed");
    }

    std::cout << "test_nontrivial_shape passed\n";
}

void test_single_query_single_key() {
    Tensor Q({ 1, 2 });

    Q.at({ 0, 0 }) = 1.0f;
    Q.at({ 0, 1 }) = 0.0f;

    Tensor K({ 1, 2 });

    K.at({ 0, 0 }) = 1.0f;
    K.at({ 0, 1 }) = 0.0f;

    Tensor V({ 1, 3 });

    V.at({ 0, 0 }) = 10.0f;
    V.at({ 0, 1 }) = 20.0f;
    V.at({ 0, 2 }) = 30.0f;

    Tensor output = attention(Q, K, V, { 0 }, { 0 }, { 1 });

    if (output.shape() != std::vector<std::size_t>{ 1, 3 }) {
        throw std::runtime_error("Single query output shape failed");
    }

    if (!close(output.at({ 0, 0 }), 10.0f) || !close(output.at({ 0, 1 }), 20.0f) ||
        !close(output.at({ 0, 2 }), 30.0f)) {
        throw std::runtime_error("Single query output value failed");
    }

    std::cout << "test_single_query_single_key passed\n";
}

// 测试：压缩后不连续逻辑位置的因果掩码。
void test_causal_mask_with_non_contiguous_positions() {
    Tensor Q({ 2, 1 });
    Tensor K({ 4, 1 });
    Tensor V({ 4, 1 });

    // Q/K 全部为 0，因此所有未屏蔽位置的
    // Attention 权重相同。
    for (std::size_t i = 0; i < 2; ++i) {
        Q.at({ i, 0 }) = 0.0f;
    }

    for (std::size_t i = 0; i < 4; ++i) {
        K.at({ i, 0 }) = 0.0f;
    }

    V.at({ 0, 0 }) = 10.0f;
    V.at({ 1, 0 }) = 20.0f;
    V.at({ 2, 0 }) = 30.0f;
    V.at({ 3, 0 }) = 40.0f;

    Tensor output = attention(Q, K, V, { 5, 8 }, { 0, 3, 5, 7 }, { 1, 1, 1, 1 });

    // Query 位置 5：
    // 允许逻辑位置 0、3、5。
    // 输出 = (10 + 20 + 30) / 3 = 20。

    if (!close(output.at({ 0, 0 }), 20.0f)) {
        throw std::runtime_error("Causal mask for query position 5 failed");
    }

    // Query 位置 8：
    // 允许逻辑位置 0、3、5、7。
    // 输出 = (10 + 20 + 30 + 40) / 4 = 25。

    if (!close(output.at({ 1, 0 }), 25.0f)) {
        throw std::runtime_error("Causal mask for query position 8 failed");
    }

    std::cout << "test_causal_mask_with_non_contiguous_positions passed\n";
}

// 测试：无效 KV 即使满足因果位置，也不能参与计算。
void test_invalid_kv_is_masked() {
    Tensor Q({ 1, 1 });
    Tensor K({ 3, 1 });
    Tensor V({ 3, 1 });

    Q.at({ 0, 0 }) = 0.0f;

    for (std::size_t i = 0; i < 3; ++i) {
        K.at({ i, 0 }) = 0.0f;
    }

    V.at({ 0, 0 }) = 10.0f;
    V.at({ 1, 0 }) = 20.0f;
    V.at({ 2, 0 }) = 30.0f;

    Tensor output = attention(Q, K, V, { 5 }, { 0, 3, 5 }, { 1, 0, 1 });

    // 位置 0 有效。
    // 位置 3 无效。
    // 位置 5 有效。
    //
    // 只能计算 (10 + 30) / 2。

    if (!close(output.at({ 0, 0 }), 20.0f)) {
        throw std::runtime_error("Invalid KV masking test failed");
    }

    std::cout << "test_invalid_kv_is_masked passed\n";
}

// 测试：没有任何可用 Key 时必须抛异常。
void test_all_keys_masked() {
    Tensor Q({ 1, 1 });
    Tensor K({ 2, 1 });
    Tensor V({ 2, 1 });

    Q.at({ 0, 0 }) = 1.0f;

    K.at({ 0, 0 }) = 1.0f;
    K.at({ 1, 0 }) = 2.0f;

    V.at({ 0, 0 }) = 10.0f;
    V.at({ 1, 0 }) = 20.0f;

    bool caught = false;

    try {
        attention(Q, K, V, { 5 }, { 6, 7 }, { 1, 1 });
    } catch (const std::invalid_argument &) {
        caught = true;
    }

    if (!caught) {
        throw std::runtime_error("All keys masked test failed");
    }

    std::cout << "test_all_keys_masked passed\n";
}

// 测试：Query 位置元数据长度错误。
void test_query_position_size_mismatch() {
    Tensor Q({ 2, 2 });
    Tensor K({ 2, 2 });
    Tensor V({ 2, 2 });

    bool caught = false;

    try {
        attention(Q, K, V, { 1 }, { 0, 1 }, { 1, 1 });
    } catch (const std::invalid_argument &) {
        caught = true;
    }

    if (!caught) {
        throw std::runtime_error("Query position size mismatch test failed");
    }

    std::cout << "test_query_position_size_mismatch passed\n";
}

// 测试：Key 有效性元数据长度错误。
void test_key_validity_size_mismatch() {
    Tensor Q({ 1, 2 });
    Tensor K({ 2, 2 });
    Tensor V({ 2, 2 });

    bool caught = false;

    try {
        attention(Q, K, V, { 1 }, { 0, 1 }, { 1 });
    } catch (const std::invalid_argument &) {
        caught = true;
    }

    if (!caught) {
        throw std::runtime_error("Key validity size mismatch test failed");
    }

    std::cout << "test_key_validity_size_mismatch passed\n";
}

// 测试：有效性标记只能是 0 或 1。
void test_invalid_validity_value() {
    Tensor Q({ 1, 1 });
    Tensor K({ 1, 1 });
    Tensor V({ 1, 1 });

    bool caught = false;

    try {
        attention(Q, K, V, { 0 }, { 0 }, { 2 });
    } catch (const std::invalid_argument &) {
        caught = true;
    }

    if (!caught) {
        throw std::runtime_error("Invalid validity value test failed");
    }

    std::cout << "test_invalid_validity_value passed\n";
}

int main() {
    test_basic_attention();

    test_numerical_stability();

    test_nontrivial_shape();

    test_single_query_single_key();

    test_causal_mask_with_non_contiguous_positions();

    test_invalid_kv_is_masked();

    test_all_keys_masked();

    test_query_position_size_mismatch();

    test_key_validity_size_mismatch();

    test_invalid_validity_value();

    std::cout << "\nAll Attention tests passed!\n";

    return 0;
}
