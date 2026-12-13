
#pragma once

#include "decoder/FrameDecoder.h"
#include "serving/http.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace serving {

struct HttpParserLimits {
    // HTTP Header 最大长度。
    std::size_t max_header_bytes{ 32 * 1024 };

    // HTTP Body 最大长度。
    std::size_t max_body_bytes{ 8 * 1024 * 1024 };

    // Header 字段数量上限。
    std::size_t max_header_count{ 100 };
};

// 只负责从 TCP 字节流中提取完整 HTTP 请求。
// 不负责将请求转换为 HttpRequest。
class HttpFrameDecoder final : public FrameDecoder {
  public:
    explicit HttpFrameDecoder(HttpParserLimits limits = {});

    [[nodiscard]] std::optional<std::string> decode(Buffer & buffer) override;

    [[nodiscard]] std::unique_ptr<FrameDecoder> clone() const override;

  private:
    HttpParserLimits limits_;
};

// 负责完整 HTTP 请求的语义解析。
class HttpParser {
  public:
    explicit HttpParser(HttpParserLimits limits = {});

    [[nodiscard]] HttpRequest parse(std::string_view raw_request) const;

  private:
    HttpParserLimits limits_;
};

}  // namespace serving
