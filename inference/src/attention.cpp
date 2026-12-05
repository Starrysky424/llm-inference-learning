
#include "attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

Tensor attention(
    const Tensor & Q,
    const Tensor & K,
    const Tensor & V,
    const std::vector<std::size_t> & query_positions,
    const std::vector<std::size_t> & key_positions,
    const std::vector<std::uint8_t> & key_validity
) {
    const auto & q_shape = Q.shape();
    const auto & k_shape = K.shape();
    const auto & v_shape = V.shape();

    // --------------------------------------------------
    // 1. 输入维度检查
    // --------------------------------------------------

    if (q_shape.size() != 2 ||
        k_shape.size() != 2 ||
        v_shape.size() != 2) {
        throw std::invalid_argument(
            "Attention requires 2D Q, K and V"
        );
    }

    const std::size_t query_len = q_shape[0];
    const std::size_t key_len = k_shape[0];

    const std::size_t head_dim = q_shape[1];
    const std::size_t value_dim = v_shape[1];

    if (query_len == 0 || key_len == 0 ||
        head_dim == 0 || value_dim == 0) {
        throw std::invalid_argument(
            "Attention dimensions must be non-zero"
        );
    }

    // Q 和 K 的特征维度必须一致。
    if (q_shape[1] != k_shape[1]) {
        throw std::invalid_argument(
            "Q and K feature dimensions do not match"
        );
    }

    // K 和 V 的序列长度必须一致。
    if (k_shape[0] != v_shape[0]) {
        throw std::invalid_argument(
            "K and V sequence lengths do not match"
        );
    }

    // --------------------------------------------------
    // 2. 位置元数据和有效性检查
    // --------------------------------------------------

    if (query_positions.size() != query_len) {
        throw std::invalid_argument(
            "query_positions size does not match Q"
        );
    }

    if (key_positions.size() != key_len) {
        throw std::invalid_argument(
            "key_positions size does not match K"
        );
    }

    if (key_validity.size() != key_len) {
        throw std::invalid_argument(
            "key_validity size does not match K"
        );
    }

    for (std::uint8_t valid : key_validity) {
        if (valid != 0 && valid != 1) {
            throw std::invalid_argument(
                "key_validity must contain only 0 or 1"
            );
        }
    }

    // --------------------------------------------------
    // 3. 初始化输出
    // --------------------------------------------------

    Tensor output({ query_len, value_dim });

    // Attention Score 的缩放系数。
    const double scale =
        std::sqrt(static_cast<double>(head_dim));

    // --------------------------------------------------
    // 4. 对每一个 Query 独立执行 Attention
    // --------------------------------------------------

    for (std::size_t i = 0; i < query_len; ++i) {

        const std::size_t query_position =
            query_positions[i];

        // 无效或未来位置使用负无穷屏蔽。
        std::vector<double> scores(
            key_len,
            -std::numeric_limits<double>::infinity()
        );

        double max_score =
            -std::numeric_limits<double>::infinity();

        bool has_valid_key = false;

        // --------------------------------------------------
        // 4.1 计算 QK^T，并应用 Causal Mask
        // --------------------------------------------------

        for (std::size_t j = 0; j < key_len; ++j) {

            // 无效 KV 不参与 Attention。
            if (key_validity[j] == 0) {
                continue;
            }

            // 使用逻辑位置，而不是物理索引。
            if (key_positions[j] > query_position) {
                continue;
            }

            double dot_product = 0.0;

            for (std::size_t d = 0; d < head_dim; ++d) {

                const double q =
                    Q.at({ i, d });

                const double k =
                    K.at({ j, d });

                if (!std::isfinite(q) ||
                    !std::isfinite(k)) {
                    throw std::invalid_argument(
                        "Q and K must contain finite values"
                    );
                }

                dot_product += q * k;
            }

            const double score =
                dot_product / scale;

            if (!std::isfinite(score)) {
                throw std::overflow_error(
                    "Attention score is not finite"
                );
            }

            scores[j] = score;

            max_score = std::max(
                max_score,
                score
            );

            has_valid_key = true;
        }

        // 当前 Query 没有任何可用 Key。
        // 不能直接执行 Softmax，否则会产生 NaN。
        if (!has_valid_key) {
            throw std::invalid_argument(
                "No valid key available for query"
            );
        }

        // --------------------------------------------------
        // 4.2 Softmax：数值稳定实现
        // --------------------------------------------------

        double exp_sum = 0.0;

        for (std::size_t j = 0; j < key_len; ++j) {

            if (!std::isfinite(scores[j])) {
                continue;
            }

            exp_sum += std::exp(
                scores[j] - max_score
            );
        }

        if (!std::isfinite(exp_sum) ||
            exp_sum <= 0.0) {
            throw std::runtime_error(
                "Invalid Softmax normalization"
            );
        }

        // --------------------------------------------------
        // 4.3 计算 Attention Output
        // --------------------------------------------------

        for (std::size_t d = 0; d < value_dim; ++d) {

            double output_value = 0.0;

            for (std::size_t j = 0; j < key_len; ++j) {

                // 跳过被屏蔽的 KV。
                if (!std::isfinite(scores[j])) {
                    continue;
                }

                const double weight =
                    std::exp(scores[j] - max_score)
                    / exp_sum;

                const double value =
                    V.at({ j, d });

                if (!std::isfinite(value)) {
                    throw std::invalid_argument(
                        "V must contain finite values"
                    );
                }

                output_value += weight * value;
            }

            const float result =
                static_cast<float>(output_value);

            if (!std::isfinite(result)) {
                throw std::overflow_error(
                    "Attention output is not finite"
                );
            }

            output.at({ i, d }) = result;
        }
    }

    return output;
}
