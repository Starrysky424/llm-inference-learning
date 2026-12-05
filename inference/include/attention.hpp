
#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// 单序列、单头、带因果掩码的教学级 Attention。
//
// Q: [query_len, head_dim]
// K: [key_len, head_dim]
// V: [key_len, value_dim]
//
// query_positions[i]:
//     Q 第 i 行对应的逻辑位置。
//
// key_positions[j]:
//     K/V 第 j 行对应的逻辑位置。
//
// key_validity[j]:
//     第 j 个 KV 项是否有效，取值只能为 0 或 1。
//
// 约束：
//     key_positions[j] <= query_positions[i]
//     key_validity[j] == 1
//
// 才允许第 i 个 Query 关注第 j 个 Key。
//
// 注意：
//     本函数不执行 RoPE。
//     Q/K 的 RoPE 位置处理由调用方负责。
Tensor attention(const Tensor &                    Q,
                 const Tensor &                    K,
                 const Tensor &                    V,
                 const std::vector<std::size_t> &  query_positions,
                 const std::vector<std::size_t> &  key_positions,
                 const std::vector<std::uint8_t> & key_validity);
