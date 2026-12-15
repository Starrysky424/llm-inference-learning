
#pragma once

#include "serving/http.hpp"
#include "serving/request.hpp"

#include <string>
#include <string_view>

namespace serving {

// 负责将 HTTP Body 中的 JSON 转换为内部 InferenceRequest。
// 不负责 HTTP 分帧和 HTTP 语义解析。
class JsonParser {
  public:
    explicit JsonParser(RequestLimits limits = {});

    // 从 HttpRequest 中解析 JSON Body。
    [[nodiscard]] InferenceRequest parse(const HttpRequest & http_request) const;

    // 直接解析 JSON 文本。
    [[nodiscard]] InferenceRequest parse(std::string_view json_body) const;

  private:
    RequestLimits limits_;
};

// 将内部 InferenceResult 序列化为 JSON 字符串。
// 只负责 JSON 数据转换，不负责 HTTP Header 和网络发送。
[[nodiscard]] std::string serialize_inference_result_json(const InferenceResult & result);

}  // namespace serving
