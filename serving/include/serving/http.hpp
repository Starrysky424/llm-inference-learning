
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace serving {

struct HttpRequest {
    std::string method;
    std::string target;
    std::string version;

    // Header 名称统一转换为小写。
    // 同名 Header 保留多个值，不在数据结构层面擅自合并。
    std::unordered_map<std::string, std::vector<std::string>> headers;

    // Body 是字节序列，不假设一定是 UTF-8 文本。
    std::string body;

    [[nodiscard]] bool has_header(std::string_view name) const;

    [[nodiscard]] const std::vector<std::string> * header_values(std::string_view name) const;

    [[nodiscard]] const std::string * header(std::string_view name) const;
};

class HttpParseError : public std::runtime_error {
  public:
    HttpParseError(int status_code, const std::string & message) :
        std::runtime_error(message),
        status_code_(status_code) {}

    [[nodiscard]] int status_code() const noexcept { return status_code_; }

  private:
    int status_code_;
};

}  // namespace serving
