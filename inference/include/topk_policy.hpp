#pragma once

#include "kv_cache.hpp"

#include <cstddef>
#include <memory>
#include <vector>

// Token 评分器接口
//
// 输入：
//   token_position：逻辑 Token 位置
//   key：该 Token 对应的 K 向量
//   value：该 Token 对应的 V 向量
//
// 输出：
//   一个有限的 float 分数
//
// 注意：分数的具体含义由评分器实现决定。
// 不能默认认为分数代表模型 Attention Importance。
class KVTokenScorer {
  public:
    virtual ~KVTokenScorer() = default;

    virtual float score(std::size_t                token_position,
                        const std::vector<float> & key,
                        const std::vector<float> & value) const = 0;
};

// Top-K 压缩策略
class TopKPolicy {
  public:
    TopKPolicy(std::size_t k, std::shared_ptr<const KVTokenScorer> scorer);

    // 返回需要保留的逻辑 Token 位置
    //
    // 返回顺序：逻辑位置升序
    std::vector<std::size_t> select_tokens(const KVCache & cache) const;

  private:
    std::size_t k_;

    std::shared_ptr<const KVTokenScorer> scorer_;
};
