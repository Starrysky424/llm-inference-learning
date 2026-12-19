#include "Buffer.h"
#include "serving/http_parser.hpp"
#include "test_common.hpp"

#include <string>

namespace {

template <typename Fn> bool throws_http_error(int expected_status, Fn && fn) {
    try {
        fn();
    } catch (const serving::HttpParseError & error) {
        return error.status_code() == expected_status;
    } catch (...) {
    }
    return false;
}

}  // namespace

int main() {
    // --------------------------------------------------------
    // HttpFrameDecoder：分段到达
    // --------------------------------------------------------
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string headers =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Length: 5\r\n"
            "\r\n";

        buffer.add_data(headers.data(), headers.size());
        // Header 完整但 Body 未到达，不消费 Buffer。
        SERVING_CHECK(!decoder.decode(buffer).has_value());
        SERVING_CHECK(buffer.read_able_bytes() == headers.size());

        const std::string body = "{\"a\"}";
        buffer.add_data(body.data(), body.size());

        auto frame = decoder.decode(buffer);
        SERVING_CHECK(frame.has_value());
        SERVING_CHECK(*frame == headers + body);
        SERVING_CHECK(buffer.read_able_bytes() == 0);
    }

    // 分段 Header：未收全不消费 Buffer。
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string part1 = "POST /v1/completions HTTP/1.1\r\nHost: lo";
        buffer.add_data(part1.data(), part1.size());

        SERVING_CHECK(!decoder.decode(buffer).has_value());
        SERVING_CHECK(buffer.read_able_bytes() == part1.size());

        const std::string part2 = "calhost\r\nContent-Length: 2\r\n\r\n";
        buffer.add_data(part2.data(), part2.size());

        SERVING_CHECK(!decoder.decode(buffer).has_value());

        const std::string body = "{}";
        buffer.add_data(body.data(), body.size());

        auto frame = decoder.decode(buffer);
        SERVING_CHECK(frame.has_value());
        SERVING_CHECK(*frame == part1 + part2 + body);
    }

    // 同一 Buffer 中保留后续请求（Pipeline 场景由上层逐条取出）。
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string request1 = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        const std::string request2 = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n[]";
        const std::string combined  = request1 + request2;

        buffer.add_data(combined.data(), combined.size());

        auto first = decoder.decode(buffer);
        SERVING_CHECK(first.has_value());
        SERVING_CHECK(*first == request1);

        auto second = decoder.decode(buffer);
        SERVING_CHECK(second.has_value());
        SERVING_CHECK(*second == request2);
        SERVING_CHECK(!decoder.decode(buffer).has_value());
    }

    // 无 Body 的请求（无 Content-Length）。
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string request = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
        buffer.add_data(request.data(), request.size());

        auto frame = decoder.decode(buffer);
        SERVING_CHECK(frame.has_value());
        SERVING_CHECK(*frame == request);
    }

    // 分帧阶段限制与非法请求。
    {
        serving::HttpParserLimits limits;
        limits.max_header_bytes = 64;
        serving::HttpFrameDecoder decoder(limits);

        Buffer buffer;

        const std::string request = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nX-Padding: "
                                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\n\r\n";
        buffer.add_data(request.data(), request.size());

        SERVING_CHECK(throws_http_error(431, [&] { decoder.decode(buffer); }));
    }
    {
        serving::HttpParserLimits limits;
        limits.max_body_bytes = 4;
        serving::HttpFrameDecoder decoder(limits);

        Buffer buffer;

        const std::string request =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\n";
        buffer.add_data(request.data(), request.size());

        SERVING_CHECK(throws_http_error(413, [&] { decoder.decode(buffer); }));
    }
    {
        serving::HttpParserLimits limits;
        limits.max_header_count = 2;
        serving::HttpFrameDecoder decoder(limits);

        Buffer buffer;

        const std::string request =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nA: 1\r\nB: 2\r\nContent-Length: 0\r\n\r\n";
        buffer.add_data(request.data(), request.size());

        SERVING_CHECK(throws_http_error(431, [&] { decoder.decode(buffer); }));
    }
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string request =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n";
        buffer.add_data(request.data(), request.size());

        SERVING_CHECK(throws_http_error(501, [&] { decoder.decode(buffer); }));
    }
    {
        serving::HttpFrameDecoder decoder;

        Buffer buffer;

        const std::string request =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx";
        buffer.add_data(request.data(), request.size());

        SERVING_CHECK(throws_http_error(400, [&] { decoder.decode(buffer); }));
    }

    // --------------------------------------------------------
    // HttpParser：完整语义解析
    // --------------------------------------------------------
    {
        serving::HttpParser parser;

        const std::string raw =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 2\r\n"
            "\r\n"
            "{}";

        const auto request = parser.parse(raw);
        SERVING_CHECK(request.method == "POST");
        SERVING_CHECK(request.target == "/v1/completions");
        SERVING_CHECK(request.version == "HTTP/1.1");
        SERVING_CHECK(request.has_header("HOST"));
        SERVING_CHECK(request.header("content-type") != nullptr);
        SERVING_CHECK(*request.header("content-type") == "application/json");
        SERVING_CHECK(request.body == "{}");
    }

    // HTTP/1.1 缺少 Host。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] {
            parser.parse("POST /v1/completions HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        }));
    }

    // 非法 Request Line。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] { parser.parse("BAD\r\n\r\n"); }));
    }

    // 不支持的版本。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(505, [&] { parser.parse("POST / HTTP/2.0\r\nHost: localhost\r\n\r\n"); }));
    }

    // Body 不完整。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] {
            parser.parse("POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nab");
        }));
    }

    // 多余尾部字节。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] {
            parser.parse("POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\nab");
        }));
    }

    // 非法 Header 名称 / 折叠 Header。
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] {
            parser.parse("POST / HTTP/1.1\r\nHost: localhost\r\nBad Name: x\r\n\r\n");
        }));
    }
    {
        serving::HttpParser parser;
        SERVING_CHECK(throws_http_error(400, [&] {
            parser.parse("POST / HTTP/1.1\r\nHost: localhost\r\n folded: x\r\n\r\n");
        }));
    }

    // HTTP/1.0 不强制 Host。
    {
        serving::HttpParser parser;
        const auto request = parser.parse("POST / HTTP/1.0\r\nContent-Length: 0\r\n\r\n");
        SERVING_CHECK(request.version == "HTTP/1.0");
    }

    // HttpResponse 序列化。
    {
        serving::HttpResponse response(200);
        response.set_json_body("{\"ok\":true}");
        const std::string wire = response.serialize();
        SERVING_CHECK(wire.find("HTTP/1.1 200 OK\r\n") == 0);
        SERVING_CHECK(wire.find("content-length: 11\r\n") != std::string::npos);
        SERVING_CHECK(wire.find("\r\n\r\n{\"ok\":true}") != std::string::npos);
    }

    std::cout << "HttpParser test passed\n";
    return 0;
}
