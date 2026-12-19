#include "serving/utf8_stream.hpp"
#include "test_common.hpp"

#include <stdexcept>
#include <string>

namespace {

template <typename Fn> bool throws_runtime_error(Fn && fn) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return true;
    } catch (...) {
    }
    return false;
}

}  // namespace

int main() {
    // ASCII 直接通过。
    {
        serving::Utf8StreamDecoder decoder;
        SERVING_CHECK(decoder.push("hello") == "hello");
        SERVING_CHECK(!decoder.has_pending_bytes());
        decoder.finish();
    }

    // 中文 3 字节字符被拆分到多个 Token。
    {
        serving::Utf8StreamDecoder decoder;

        SERVING_CHECK(decoder.push("\xE4").empty());
        SERVING_CHECK(decoder.has_pending_bytes());

        SERVING_CHECK(decoder.push("\xBD").empty());

        const std::string complete = decoder.push("\xA0");
        SERVING_CHECK(complete == "你");
        SERVING_CHECK(!decoder.has_pending_bytes());
        decoder.finish();
    }

    // 4 字节 emoji 拆成 2 + 2。
    {
        serving::Utf8StreamDecoder decoder;

        SERVING_CHECK(decoder.push("\xF0\x9F").empty());
        SERVING_CHECK(decoder.push("\x98\x80") == "\xF0\x9F\x98\x80");
        decoder.finish();
    }

    // 一个 chunk 中包含多个字符。
    {
        serving::Utf8StreamDecoder decoder;

        const std::string chunk = "A\xE4\xBD\xA0\xE5\xA5\xBD";
        SERVING_CHECK(decoder.push(chunk) == chunk);
        decoder.finish();
    }

    // 跨 chunk 的多个字符。
    {
        serving::Utf8StreamDecoder decoder;

        SERVING_CHECK(decoder.push("ab\xE4\xBD") == "ab");
        SERVING_CHECK(decoder.push("\xA0" "cd") == "\xE4\xBD\xA0" "cd");
    }

    // 末尾不完整字节：finish 报错，discard_pending 后可安全结束。
    {
        serving::Utf8StreamDecoder decoder;

        SERVING_CHECK(decoder.push("\xE4\xBD").empty());
        SERVING_CHECK(decoder.has_pending_bytes());
        SERVING_CHECK(throws_runtime_error([&] { decoder.finish(); }));

        decoder.discard_pending();
        SERVING_CHECK(!decoder.has_pending_bytes());
        decoder.finish();
    }

    // 非法 UTF-8 序列。
    {
        serving::Utf8StreamDecoder decoder;
        SERVING_CHECK(throws_runtime_error([&] { decoder.push("\xFF"); }));
    }
    {
        serving::Utf8StreamDecoder decoder;
        SERVING_CHECK(throws_runtime_error([&] { decoder.push("\xE4\x20"); }));
    }
    {
        serving::Utf8StreamDecoder decoder;
        // 过长编码。
        SERVING_CHECK(throws_runtime_error([&] { decoder.push("\xE0\x80\x80"); }));
    }
    {
        serving::Utf8StreamDecoder decoder;
        // 代理区。
        SERVING_CHECK(throws_runtime_error([&] { decoder.push("\xED\xA0\x80"); }));
    }
    {
        serving::Utf8StreamDecoder decoder;
        // 超出 Unicode 范围。
        SERVING_CHECK(throws_runtime_error([&] { decoder.push("\xF4\x90\x80\x80"); }));
    }

    std::cout << "Utf8StreamDecoder test passed\n";
    return 0;
}
