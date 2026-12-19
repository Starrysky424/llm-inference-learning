
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace serving {

class Utf8StreamDecoder {
  public:
    // 输入一段 Token 字节。
    // 返回当前已经组成完整 UTF-8 字符的部分。
    std::string push(std::string_view bytes) {
        pending_.append(bytes.data(), bytes.size());

        std::size_t position = 0;

        while (position < pending_.size()) {
            const auto lead = static_cast<unsigned char>(pending_[position]);

            std::size_t length = 0;

            if (lead <= 0x7F) {
                length = 1;
            } else if (lead >= 0xC2 && lead <= 0xDF) {
                length = 2;
            } else if (lead >= 0xE0 && lead <= 0xEF) {
                length = 3;
            } else if (lead >= 0xF0 && lead <= 0xF4) {
                length = 4;
            } else {
                throw std::runtime_error("invalid UTF-8 leading byte");
            }

            const std::size_t available = pending_.size() - position;

            const std::size_t check_count = available < length ? available : length;

            // 检查已经到达的后续字节。
            for (std::size_t i = 1; i < check_count; ++i) {
                const auto ch = static_cast<unsigned char>(pending_[position + i]);

                if ((ch & 0xC0) != 0x80) {
                    throw std::runtime_error("invalid UTF-8 continuation byte");
                }

                // 防止过长编码、代理区和超出 Unicode 范围。
                if (i == 1) {
                    if (lead == 0xE0 && ch < 0xA0) {
                        throw std::runtime_error("invalid UTF-8 overlong sequence");
                    }

                    if (lead == 0xED && ch > 0x9F) {
                        throw std::runtime_error("invalid UTF-8 surrogate sequence");
                    }

                    if (lead == 0xF0 && ch < 0x90) {
                        throw std::runtime_error("invalid UTF-8 overlong sequence");
                    }

                    if (lead == 0xF4 && ch > 0x8F) {
                        throw std::runtime_error("UTF-8 code point exceeds Unicode range");
                    }
                }
            }

            // 当前 Token 数据不足以组成完整字符。
            // 保留剩余字节，等待下一个 Token。
            if (available < length) {
                break;
            }

            position += length;
        }

        std::string complete = pending_.substr(0, position);

        pending_.erase(0, position);

        return complete;
    }

    // 推理结束时调用。
    // 如果还有未组成完整字符的字节，说明输出不完整。
    void finish() const {
        if (!pending_.empty()) {
            throw std::runtime_error("incomplete UTF-8 sequence at end of generation");
        }
    }

    void reset() { pending_.clear(); }

    // 生成结束时丢弃未组成完整字符的尾部字节。
    // 例如 max_new_tokens 恰好截断在多字节 UTF-8 字符中间时，
    // 保留这些字节会输出非法 UTF-8。
    void discard_pending() { pending_.clear(); }

    [[nodiscard]] bool has_pending_bytes() const noexcept { return !pending_.empty(); }

  private:
    std::string pending_;
};

}  // namespace serving
