
#include "serving/http_parser.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace serving {
namespace {

constexpr std::string_view kHeaderTerminator = "\r\n\r\n";
constexpr std::string_view kCrlf             = "\r\n";

struct ParsedHeader {
    std::string name;
    std::string value;
};

std::string to_lower(std::string_view input) {
    std::string result;
    result.reserve(input.size());

    for (unsigned char ch : input) {
        result.push_back(static_cast<char>(std::tolower(ch)));
    }

    return result;
}

bool is_token_char(unsigned char ch) {
    if (std::isalnum(ch)) {
        return true;
    }

    constexpr std::string_view extra = "!#$%&'*+-.^_`|~";

    return extra.find(static_cast<char>(ch)) != std::string_view::npos;
}

bool is_valid_token(std::string_view value) {
    if (value.empty()) {
        return false;
    }

    for (unsigned char ch : value) {
        if (!is_token_char(ch)) {
            return false;
        }
    }

    return true;
}

std::string_view trim_ows(std::string_view value) {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1);
    }

    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
        value.remove_suffix(1);
    }

    return value;
}

void validate_header_value(std::string_view value) {
    for (unsigned char ch : value) {
        // Header Value 允许 HTAB，但不允许其他控制字符。
        if ((ch < 0x20 && ch != '\t') || ch == 0x7f) {
            throw HttpParseError(400, "invalid control character in header value");
        }
    }
}

std::vector<ParsedHeader> parse_header_fields(std::string_view header_section, std::size_t max_header_count) {
    std::vector<ParsedHeader> headers;

    std::size_t position = 0;

    while (position < header_section.size()) {
        const std::size_t line_end = header_section.find(kCrlf, position);

        const std::size_t end = line_end == std::string_view::npos ? header_section.size() : line_end;

        const std::string_view line = header_section.substr(position, end - position);

        if (line.empty()) {
            break;
        }

        // 不支持旧式 Header Folding。
        if (line.front() == ' ' || line.front() == '\t') {
            throw HttpParseError(400, "obsolete folded header is not supported");
        }

        const std::size_t colon = line.find(':');

        if (colon == std::string_view::npos || colon == 0) {
            throw HttpParseError(400, "malformed HTTP header");
        }

        const std::string_view name = line.substr(0, colon);

        if (!is_valid_token(name)) {
            throw HttpParseError(400, "invalid HTTP header name");
        }

        const std::string_view raw_value = line.substr(colon + 1);

        const std::string_view value = trim_ows(raw_value);

        validate_header_value(value);

        headers.push_back({ to_lower(name), std::string(value) });

        if (headers.size() > max_header_count) {
            throw HttpParseError(431, "too many HTTP header fields");
        }

        if (line_end == std::string_view::npos) {
            break;
        }

        position = line_end + kCrlf.size();
    }

    return headers;
}

std::optional<std::size_t> parse_content_length(const std::vector<ParsedHeader> & headers, std::size_t max_body_bytes) {
    std::optional<std::size_t> content_length;
    bool                       has_transfer_encoding = false;

    for (const auto & header : headers) {
        if (header.name == "transfer-encoding") {
            has_transfer_encoding = true;
        }

        if (header.name != "content-length") {
            continue;
        }

        // 为避免请求走私和不同解析器之间的歧义，
        // 第一版明确拒绝重复 Content-Length。
        if (content_length.has_value()) {
            throw HttpParseError(400, "duplicate Content-Length header");
        }

        if (header.value.empty()) {
            throw HttpParseError(400, "empty Content-Length");
        }

        std::size_t parsed_value = 0;

        const char * begin = header.value.data();
        const char * end   = begin + header.value.size();

        const auto result = std::from_chars(begin, end, parsed_value);

        if (result.ec != std::errc{} || result.ptr != end) {
            throw HttpParseError(400, "invalid Content-Length");
        }

        if (parsed_value > max_body_bytes) {
            throw HttpParseError(413, "HTTP body exceeds configured limit");
        }

        content_length = parsed_value;
    }

    // 第一版只支持 Content-Length 定长 Body。
    // 不支持 chunked Transfer-Encoding。
    if (has_transfer_encoding) {
        if (content_length.has_value()) {
            throw HttpParseError(400,
                                 "Transfer-Encoding and Content-Length "
                                 "must not be used together");
        }

        throw HttpParseError(501, "Transfer-Encoding is not supported");
    }

    return content_length;
}

std::vector<ParsedHeader> parse_header_block_for_framing(std::string_view         header_block,
                                                         const HttpParserLimits & limits) {
    const std::size_t request_line_end = header_block.find(kCrlf);

    // 没有普通 Header 字段。
    if (request_line_end == std::string_view::npos) {
        return {};
    }

    const std::string_view fields = header_block.substr(request_line_end + kCrlf.size());

    return parse_header_fields(fields, limits.max_header_count);
}

std::size_t get_body_length(const std::vector<ParsedHeader> & headers, const HttpParserLimits & limits) {
    const auto content_length = parse_content_length(headers, limits.max_body_bytes);

    // 没有 Content-Length 时，按无 Body 请求处理。
    return content_length.value_or(0);
}

void validate_request_line(std::string_view request_line, HttpRequest & request) {
    const std::size_t first_space = request_line.find(' ');

    if (first_space == std::string_view::npos || first_space == 0) {
        throw HttpParseError(400, "malformed HTTP request line");
    }

    const std::size_t second_space = request_line.find(' ', first_space + 1);

    if (second_space == std::string_view::npos || second_space == first_space + 1 ||
        second_space == request_line.size() - 1) {
        throw HttpParseError(400, "malformed HTTP request line");
    }

    // Request Line 必须恰好包含两个分隔空格。
    if (request_line.find(' ', second_space + 1) != std::string_view::npos) {
        throw HttpParseError(400, "invalid whitespace in HTTP request line");
    }

    const std::string_view method = request_line.substr(0, first_space);

    const std::string_view target = request_line.substr(first_space + 1, second_space - first_space - 1);

    const std::string_view version = request_line.substr(second_space + 1);

    if (!is_valid_token(method)) {
        throw HttpParseError(400, "invalid HTTP method");
    }

    if (target.empty()) {
        throw HttpParseError(400, "empty HTTP request target");
    }

    for (unsigned char ch : target) {
        if (ch <= 0x20 || ch == 0x7f) {
            throw HttpParseError(400, "invalid character in request target");
        }
    }

    if (version != "HTTP/1.0" && version != "HTTP/1.1") {
        throw HttpParseError(505, "HTTP version is not supported");
    }

    request.method  = std::string(method);
    request.target  = std::string(target);
    request.version = std::string(version);
}

}  // namespace

bool HttpRequest::has_header(std::string_view name) const {
    return headers.find(to_lower(name)) != headers.end();
}

const std::vector<std::string> * HttpRequest::header_values(std::string_view name) const {
    const auto it = headers.find(to_lower(name));

    if (it == headers.end()) {
        return nullptr;
    }

    return &it->second;
}

const std::string * HttpRequest::header(std::string_view name) const {
    const auto * values = header_values(name);

    if (values == nullptr || values->empty()) {
        return nullptr;
    }

    return &values->front();
}

HttpFrameDecoder::HttpFrameDecoder(HttpParserLimits limits) : limits_(limits) {
    if (limits_.max_header_bytes == 0 || limits_.max_body_bytes == 0 || limits_.max_header_count == 0) {
        throw std::invalid_argument("HTTP parser limits must be greater than zero");
    }
}

std::optional<std::string> HttpFrameDecoder::decode(Buffer & buffer) {
    const std::size_t readable = buffer.read_able_bytes();

    if (readable == 0) {
        return std::nullopt;
    }

    const std::string_view input(buffer.get(), readable);

    const std::size_t header_end = input.find(kHeaderTerminator);

    if (header_end == std::string_view::npos) {
        // Header 尚未完整到达。
        // 不消费 Buffer，等待下一次 recv。
        if (readable > limits_.max_header_bytes) {
            throw HttpParseError(431, "HTTP header exceeds configured limit");
        }

        return std::nullopt;
    }

    const std::size_t header_bytes = header_end + kHeaderTerminator.size();

    if (header_bytes > limits_.max_header_bytes) {
        throw HttpParseError(431, "HTTP header exceeds configured limit");
    }

    const std::string_view header_block = input.substr(0, header_end);

    const auto headers = parse_header_block_for_framing(header_block, limits_);

    const std::size_t body_bytes = get_body_length(headers, limits_);

    if (body_bytes > std::numeric_limits<std::size_t>::max() - header_bytes) {
        throw HttpParseError(400, "HTTP request length overflow");
    }

    const std::size_t total_bytes = header_bytes + body_bytes;

    if (readable < total_bytes) {
        // Header 完整，但 Body 尚未完整。
        // 例如 Content-Length=100，当前只收到 60 字节。
        // 必须保留整个请求，不得消费任何字节。
        return std::nullopt;
    }

    // 只提取一条完整请求。
    // 如果后面还有下一个 HTTP 请求，保留在 Buffer 中。
    std::string frame(input.data(), total_bytes);

    buffer.fetch(total_bytes);

    return frame;
}

std::unique_ptr<FrameDecoder> HttpFrameDecoder::clone() const {
    return std::make_unique<HttpFrameDecoder>(limits_);
}

HttpParser::HttpParser(HttpParserLimits limits) : limits_(limits) {
    if (limits_.max_header_bytes == 0 || limits_.max_body_bytes == 0 || limits_.max_header_count == 0) {
        throw std::invalid_argument("HTTP parser limits must be greater than zero");
    }
}

HttpRequest HttpParser::parse(std::string_view raw_request) const {
    const std::size_t header_end = raw_request.find(kHeaderTerminator);

    if (header_end == std::string_view::npos) {
        throw HttpParseError(400, "incomplete HTTP request header");
    }

    const std::size_t header_bytes = header_end + kHeaderTerminator.size();

    if (header_bytes > limits_.max_header_bytes) {
        throw HttpParseError(431, "HTTP header exceeds configured limit");
    }

    const std::string_view header_block = raw_request.substr(0, header_end);

    const std::size_t request_line_end = header_block.find(kCrlf);

    const std::string_view request_line =
        request_line_end == std::string_view::npos ? header_block : header_block.substr(0, request_line_end);

    const std::string_view header_fields = request_line_end == std::string_view::npos ?
                                               std::string_view{} :
                                               header_block.substr(request_line_end + kCrlf.size());

    HttpRequest request;

    validate_request_line(request_line, request);

    const auto parsed_headers = parse_header_fields(header_fields, limits_.max_header_count);

    for (const auto & header : parsed_headers) {
        request.headers[header.name].push_back(header.value);
    }

    const std::size_t body_bytes = get_body_length(parsed_headers, limits_);

    if (body_bytes > std::numeric_limits<std::size_t>::max() - header_bytes) {
        throw HttpParseError(400, "HTTP request length overflow");
    }

    const std::size_t expected_bytes = header_bytes + body_bytes;

    if (raw_request.size() < expected_bytes) {
        throw HttpParseError(400, "incomplete HTTP request body");
    }

    if (raw_request.size() > expected_bytes) {
        throw HttpParseError(400, "unexpected trailing bytes in HTTP request");
    }

    if (request.version == "HTTP/1.1" && !request.has_header("host")) {
        throw HttpParseError(400, "HTTP/1.1 request requires Host header");
    }

    request.body.assign(raw_request.data() + header_bytes, body_bytes);

    return request;
}

}  // namespace serving
