#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace serving {

// =========================
// HTTP Request
// =========================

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

// =========================
// HTTP Parse Error
// =========================

class HttpParseError: public std::runtime_error {
  public:
    HttpParseError(int status_code, const std::string & message) :
        std::runtime_error(message),
        status_code_(status_code) {}

    [[nodiscard]] int status_code() const noexcept { return status_code_; }

  private:
    int status_code_;
};

// =========================
// HTTP Response Error
// =========================

class HttpResponseError : public std::runtime_error {
  public:
    explicit HttpResponseError(const std::string & message) : std::runtime_error(message) {}
};

// =========================
// HTTP Response
// =========================

class HttpResponse {
  public:
    explicit HttpResponse(int status_code = 200);

    void set_status(int status_code);

    // Header 名称统一转换为小写。
    // Content-Length 由序列化层自动管理。
    void set_header(std::string name, std::string value);

    void remove_header(std::string_view name);

    [[nodiscard]] const std::string * header(std::string_view name) const;

    // Body 按字节序列处理，支持 UTF-8 和二进制数据。
    void set_body(std::string body);

    // 参数必须是调用者已经编码好的 JSON 文本。
    // 本方法不负责 JSON 序列化。
    void set_json_body(std::string json);

    [[nodiscard]] int status_code() const noexcept { return status_code_; }

    [[nodiscard]] const std::string & body() const noexcept { return body_; }

    [[nodiscard]] const std::map<std::string, std::string> & headers() const noexcept { return headers_; }

    // 只序列化状态行和 Header，不自动生成 Content-Length。
    // 为后续 SSE 等流式响应预留。
    [[nodiscard]] std::string serialize_head() const;

    // 序列化完整 HTTP/1.1 响应，自动生成 Content-Length。
    [[nodiscard]] std::string serialize() const;

  private:
    static void validate_status_code(int status_code);

    static std::string normalize_header_name(std::string_view name);

    static void validate_header_value(std::string_view value);

    static bool is_body_forbidden_status(int status_code) noexcept;

    static std::string reason_phrase(int status_code);

    void append_status_line_and_headers(std::string & output) const;

  private:
    int status_code_;

    // Header 名称统一小写并按名称排序。
    std::map<std::string, std::string> headers_;

    std::string body_;
};

}  // namespace serving
