#include "serving/json_parser.hpp"
#include "test_common.hpp"

#include <string>

namespace {

template <typename Fn> bool throws_request_error(int expected_status, Fn && fn) {
    try {
        fn();
    } catch (const serving::RequestError & error) {
        return error.status_code() == expected_status;
    } catch (...) {
    }
    return false;
}

}  // namespace

int main() {
    serving::JsonParser parser;

    // 基本请求与默认值。
    {
        const auto request = parser.parse(R"({"prompt":"hello"})");
        SERVING_CHECK(request.prompt == "hello");
        SERVING_CHECK(request.max_new_tokens == 128);
        SERVING_CHECK(!request.stream);
        SERVING_CHECK(request.sampling.temperature == 1.0f);
    }

    // 完整字段。
    {
        const auto request = parser.parse(
            R"({"prompt":"你好","max_new_tokens":16,"stream":true,"sampling":{"temperature":0.5,"top_k":10,"top_p":0.9,"seed":7,"greedy":true}})");
        SERVING_CHECK(request.prompt == "你好");
        SERVING_CHECK(request.max_new_tokens == 16);
        SERVING_CHECK(request.stream);
        SERVING_CHECK(request.sampling.top_k == 10);
        SERVING_CHECK(request.sampling.greedy);
    }

    // 通过 HttpRequest 解析。
    {
        serving::HttpRequest http;
        http.body = R"({"prompt":"from-http"})";

        const auto request = parser.parse(http);
        SERVING_CHECK(request.prompt == "from-http");
    }

    // 错误场景。
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(""); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse("{bad json"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse("[]"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":123})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":"a","unknown":1})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":"a","max_new_tokens":-1})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":"a","max_new_tokens":0})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":"a","max_new_tokens":99999})"); }));
    SERVING_CHECK(throws_request_error(400, [&] { parser.parse(R"({"prompt":"a","stream":"yes"})"); }));
    SERVING_CHECK(throws_request_error(400, [&] {
        (void) parser.parse("{\"prompt\":\"a\",\"sampling\":{\"temperature\":0}}");
    }));
    SERVING_CHECK(throws_request_error(400, [&] {
        (void) parser.parse("{\"prompt\":\"a\",\"sampling\":{\"top_p\":2}}");
    }));
    SERVING_CHECK(throws_request_error(400, [&] {
        (void) parser.parse("{\"prompt\":\"a\",\"sampling\":{\"bad\":1}}");
    }));

    // 大小限制。
    {
        serving::RequestLimits limits;
        limits.max_json_bytes = 8;
        serving::JsonParser small_parser(limits);
        SERVING_CHECK(throws_request_error(413, [&] { small_parser.parse(R"({"prompt":"hello"})"); }));
    }

    // 结果序列化。
    {
        serving::InferenceResult result;
        result.text             = "你好";
        result.generated_tokens = 2;

        const std::string json = serving::serialize_inference_result_json(result);
        SERVING_CHECK(json.find("\"generated_tokens\":2") != std::string::npos);
        SERVING_CHECK(json.find("你好") != std::string::npos);
    }

    std::cout << "JsonParser test passed\n";
    return 0;
}
