#include "serving/http.hpp"

#include <utility>

namespace serving {
namespace {

// HTTP Header 名称必须符合 token 规则。
// 这里使用 ASCII 判断，不依赖当前系统 Locale。
bool is_token_char(unsigned char ch) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) {
        return true;
    }

    constexpr std::string_view extra = "!#$%&'*+-.^_`|~";

    return extra.find(static_cast<char>(ch)) != std::string_view::npos;
}

}  // namespace

// =========================
// Construction
// =========================

HttpResponse::HttpResponse(int status_code) : status_code_(status_code) {
    validate_status_code(status_code_);
}

// =========================
// Status
// =========================

void HttpResponse::validate_status_code(int status_code) {
    if (status_code < 100 || status_code > 599) {
        throw HttpResponseError("HTTP status code must be in the range 100-599");
    }
}

void HttpResponse::set_status(int status_code) {
    validate_status_code(status_code);

    status_code_ = status_code;
}

// =========================
// Header
// =========================

std::string HttpResponse::normalize_header_name(std::string_view name) {
    if (name.empty()) {
        throw HttpResponseError("HTTP header name cannot be empty");
    }

    std::string normalized;
    normalized.reserve(name.size());

    for (unsigned char ch : name) {
        if (!is_token_char(ch)) {
            throw HttpResponseError("invalid character in HTTP header name");
        }

        // HTTP Header 名称不区分大小写。
        // 内部统一保存为小写，避免重复字段。
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<unsigned char>(ch - 'A' + 'a');
        }

        normalized.push_back(static_cast<char>(ch));
    }

    return normalized;
}

void HttpResponse::validate_header_value(std::string_view value) {
    for (unsigned char ch : value) {
        // 允许 HTAB。
        // 拒绝其他控制字符，防止 CRLF Header 注入。
        if ((ch < 0x20 && ch != '\t') || ch == 0x7f) {
            throw HttpResponseError("invalid control character in HTTP header value");
        }
    }
}

void HttpResponse::set_header(std::string name, std::string value) {
    std::string normalized_name = normalize_header_name(name);

    validate_header_value(value);

    // Content-Length 必须由 serialize() 根据 Body 自动计算。
    // 不允许调用者设置，避免出现两个不同的长度来源。
    if (normalized_name == "content-length") {
        throw HttpResponseError("Content-Length is managed automatically");
    }

    headers_[std::move(normalized_name)] = std::move(value);
}

void HttpResponse::remove_header(std::string_view name) {
    const std::string normalized_name = normalize_header_name(name);

    if (normalized_name == "content-length") {
        throw HttpResponseError("Content-Length is managed automatically");
    }

    headers_.erase(normalized_name);
}

const std::string * HttpResponse::header(std::string_view name) const {
    const std::string normalized_name = normalize_header_name(name);

    const auto it = headers_.find(normalized_name);

    if (it == headers_.end()) {
        return nullptr;
    }

    return &it->second;
}

// =========================
// Body
// =========================

void HttpResponse::set_body(std::string body) {
    body_ = std::move(body);
}

void HttpResponse::set_json_body(std::string json) {
    set_header("content-type", "application/json; charset=utf-8");

    body_ = std::move(json);
}

// =========================
// Status Reason Phrase
// =========================

std::string HttpResponse::reason_phrase(int status_code) {
    switch (status_code) {
        case 100:
            return "Continue";
        case 101:
            return "Switching Protocols";

        case 200:
            return "OK";
        case 201:
            return "Created";
        case 202:
            return "Accepted";
        case 204:
            return "No Content";
        case 205:
            return "Reset Content";
        case 206:
            return "Partial Content";

        case 301:
            return "Moved Permanently";
        case 302:
            return "Found";
        case 303:
            return "See Other";
        case 304:
            return "Not Modified";
        case 307:
            return "Temporary Redirect";
        case 308:
            return "Permanent Redirect";

        case 400:
            return "Bad Request";
        case 401:
            return "Unauthorized";
        case 403:
            return "Forbidden";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 408:
            return "Request Timeout";
        case 409:
            return "Conflict";
        case 413:
            return "Content Too Large";
        case 415:
            return "Unsupported Media Type";
        case 422:
            return "Unprocessable Content";
        case 429:
            return "Too Many Requests";

        case 500:
            return "Internal Server Error";
        case 501:
            return "Not Implemented";
        case 502:
            return "Bad Gateway";
        case 503:
            return "Service Unavailable";
        case 504:
            return "Gateway Timeout";

        default:
            return "Unknown";
    }
}

// =========================
// Body Semantics
// =========================

bool HttpResponse::is_body_forbidden_status(int status_code) noexcept {
    // 1xx、204、205、304 响应不携带消息 Body。
    return (status_code >= 100 && status_code < 200) || status_code == 204 || status_code == 205 || status_code == 304;
}

// =========================
// Serialization
// =========================

void HttpResponse::append_status_line_and_headers(std::string & output) const {
    output += "HTTP/1.1 ";
    output += std::to_string(status_code_);
    output += ' ';
    output += reason_phrase(status_code_);
    output += "\r\n";

    for (const auto & [name, value] : headers_) {
        output += name;
        output += ": ";
        output += value;
        output += "\r\n";
    }
}

std::string HttpResponse::serialize_head() const {
    std::string output;

    append_status_line_and_headers(output);

    // Header 区域结束。
    output += "\r\n";

    // 注意：
    // 这里不自动添加 Content-Length。
    // 后续 SSE 等流式响应需要由流式传输层决定消息边界。
    return output;
}

std::string HttpResponse::serialize() const {
    // 完整响应序列化不负责 HTTP Chunked 编码。
    // 如果设置了 Transfer-Encoding，应交给专门的流式发送实现处理。
    if (headers_.find("transfer-encoding") != headers_.end()) {
        throw HttpResponseError("serialize() does not support Transfer-Encoding");
    }

    // 不允许无 Body 状态码携带 Body。
    if (is_body_forbidden_status(status_code_) && !body_.empty()) {
        throw HttpResponseError("this HTTP status code must not contain a response body");
    }

    std::string output;

    append_status_line_and_headers(output);

    // 这些状态码不发送 Content-Length。
    const bool content_length_forbidden =
        (status_code_ >= 100 && status_code_ < 200) || status_code_ == 204 || status_code_ == 304;

    if (!content_length_forbidden) {
        output += "content-length: ";
        output += std::to_string(body_.size());
        output += "\r\n";
    }

    // Header 与 Body 之间必须有一个空行。
    output += "\r\n";

    // std::string 按字节保存数据。
    // append(data, size) 不会因为 '\0' 而截断二进制 Body。
    output.append(body_.data(), body_.size());

    return output;
}

}  // namespace serving
