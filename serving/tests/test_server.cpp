#include "Config.h"
#include "EventLoop.h"
#include "serving/llama_backend.hpp"
#include "serving/server.hpp"
#include "test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace {

using namespace std::chrono_literals;

int pick_free_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    SERVING_CHECK(fd >= 0);

    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = 0;

    SERVING_CHECK(::bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0);

    socklen_t length = sizeof(address);
    SERVING_CHECK(::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) == 0);

    const int port = ntohs(address.sin_port);
    ::close(fd);
    return port;
}

class Client {
  public:
    explicit Client(int port, int recv_buffer_bytes = 0) {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        SERVING_CHECK(fd_ >= 0);

        if (recv_buffer_bytes > 0) {
            const int value = recv_buffer_bytes;
            SERVING_CHECK(::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &value, sizeof(value)) == 0);
        }

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port   = htons(static_cast<uint16_t>(port));
        SERVING_CHECK(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);

        bool connected = false;

        for (int attempt = 0; attempt < 100 && !connected; ++attempt) {
            if (::connect(fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0) {
                connected = true;
                break;
            }

            std::this_thread::sleep_for(10ms);
        }

        SERVING_CHECK(connected);
    }

    ~Client() { close(); }

    Client(const Client &)             = delete;
    Client & operator=(const Client &) = delete;

    void send_all(const std::string & data) {
        std::size_t sent = 0;

        while (sent < data.size()) {
            const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            SERVING_CHECK(n > 0);
            sent += static_cast<std::size_t>(n);
        }
    }

    void shutdown_write() { ::shutdown(fd_, SHUT_WR); }

    std::string read_until(const std::string & marker, int timeout_ms = 3000) {
        std::string output;

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

        std::size_t search_from = 0;

        while (true) {
            if (output.find(marker, search_from) != std::string::npos) {
                break;
            }

            if (output.size() >= marker.size()) {
                search_from = output.size() - marker.size() + 1;
            }

            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());

            if (remaining.count() <= 0) {
                break;
            }

            pollfd pfd{};
            pfd.fd      = fd_;
            pfd.events  = POLLIN;
            const int ready = ::poll(&pfd, 1, static_cast<int>(remaining.count()));

            if (ready <= 0) {
                break;
            }

            char buffer[16384];
            const ssize_t n = ::recv(fd_, buffer, sizeof(buffer), 0);

            if (n <= 0) {
                break;
            }

            output.append(buffer, static_cast<std::size_t>(n));
        }

        return output;
    }

    std::string read_http_response(int timeout_ms = 3000) {
        const std::string headers = read_until("\r\n\r\n", timeout_ms);
        const auto header_end = headers.find("\r\n\r\n");

        if (header_end == std::string::npos) {
            return headers;
        }

        // 解析 Content-Length，读取完整 Body。
        std::string lower = headers.substr(0, header_end);
        for (char & ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }

        std::size_t content_length = 0;
        const auto length_pos = lower.find("content-length:");

        if (length_pos != std::string::npos) {
            const auto value_start = length_pos + std::strlen("content-length:");
            const auto line_end    = lower.find("\r\n", value_start);
            content_length = static_cast<std::size_t>(
                std::stoul(headers.substr(value_start, line_end - value_start)));
        }

        const std::size_t expected = header_end + 4 + content_length;

        std::string response = headers;

        while (response.size() < expected) {
            pollfd pfd{};
            pfd.fd     = fd_;
            pfd.events = POLLIN;

            if (::poll(&pfd, 1, timeout_ms) <= 0) {
                break;
            }

            char buffer[4096];
            const ssize_t n = ::recv(fd_, buffer, sizeof(buffer), 0);

            if (n <= 0) {
                break;
            }

            response.append(buffer, static_cast<std::size_t>(n));
        }

        return response;
    }

    void close() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

  private:
    int fd_{-1};
};

class FakeBackend final : public serving::InferenceBackend {
  public:
    enum class Mode { Echo, Slow, BlockUntilCancelled, Burst };

    explicit FakeBackend(Mode mode = Mode::Echo) : mode_(mode) {}

    serving::LlamaGenerationResult generate(const serving::InferenceRequest & request,
                                            const CancelCheck &               should_cancel) override {
        return generate(request, should_cancel, {});
    }

    serving::LlamaGenerationResult generate(const serving::InferenceRequest & request,
                                            const CancelCheck &               should_cancel,
                                            const serving::InferenceBackend::TokenCallback &    on_token) override {
        if (should_cancel && should_cancel()) {
            throw serving::InferenceCancelled();
        }

        ++started_;

        if (mode_ == Mode::Slow) {
            for (int i = 0; i < 30; ++i) {
                if (should_cancel && should_cancel()) {
                    ++cancelled_;
                    throw serving::InferenceCancelled();
                }

                std::this_thread::sleep_for(10ms);
            }

            serving::LlamaGenerationResult result;
            result.text             = "slow";
            result.generated_tokens = 1;
            return result;
        }

        if (mode_ == Mode::BlockUntilCancelled) {
            while (true) {
                if (should_cancel && should_cancel()) {
                    ++cancelled_;
                    throw serving::InferenceCancelled();
                }

                std::this_thread::sleep_for(1ms);
            }
        }

        if (mode_ == Mode::Burst) {
            const std::string chunk(8192, 'a');

            if (request.stream && on_token) {
                for (int i = 0; i < 1024; ++i) {
                    if (should_cancel && should_cancel()) {
                        ++cancelled_;
                        throw serving::InferenceCancelled();
                    }

                    on_token(chunk);
                }
            }

            serving::LlamaGenerationResult result;
            result.text             = "burst";
            result.generated_tokens = 1024;
            return result;
        }

        if (request.stream && on_token) {
            on_token("你");
            on_token("好");
            on_token("世界");
        }

        serving::LlamaGenerationResult result;
        result.text             = request.stream ? "你好世界" : "hello world";
        result.generated_tokens = request.stream ? 3 : 2;
        return result;
    }

    int started() const noexcept { return started_.load(); }
    int cancelled() const noexcept { return cancelled_.load(); }

  private:
    Mode             mode_;
    std::atomic<int> started_{ 0 };
    std::atomic<int> cancelled_{ 0 };
};

Config make_config(int port) {
    Config config;
    config.port             = port;
    config.thread_count     = 1;
    config.backlog          = 16;
    config.max_events       = 1024;
    config.epoll_timeout_ms = 10;
    config.recv_buffer_size = 65536;
    return config;
}

serving::ServerConfig make_server_config(int timeout_ms, std::size_t task_capacity = 8,
                                         std::size_t result_capacity = 32,
                                         std::size_t high_watermark = 1024 * 1024,
                                         std::size_t low_watermark = 512 * 1024) {
    serving::ServerConfig config;
    config.engine.task_queue_capacity   = task_capacity;
    config.engine.result_queue_capacity = result_capacity;
    config.max_output_bytes             = high_watermark;
    config.output_low_watermark         = low_watermark;
    config.result_poll_interval         = 5ms;
    config.request_timeout              = std::chrono::milliseconds(timeout_ms);
    return config;
}

struct Harness {
    Config                config;
    EventLoop             loop;
    FakeBackend           backend;
    serving::Server       server;
    std::thread           loop_thread;

    Harness(FakeBackend::Mode mode, int timeout_ms, std::size_t task_capacity = 8,
            std::size_t result_capacity = 32, std::size_t high_watermark = 1024 * 1024,
            std::size_t low_watermark = 512 * 1024) :
        config(make_config(pick_free_port())),
        loop(config),
        backend(mode),
        server(loop, backend,
               make_server_config(timeout_ms, task_capacity, result_capacity, high_watermark, low_watermark)) {
        loop_thread = std::thread([this] { loop.run(); });
        std::this_thread::sleep_for(30ms);
    }

    ~Harness() {
        loop.stop();

        if (loop_thread.joinable()) {
            loop_thread.join();
        }
    }

    int port() const { return config.port; }
};

std::string make_request(const std::string & body) {
    return "POST /v1/completions HTTP/1.1\r\n"
           "Host: localhost\r\n"
           "Content-Type: application/json\r\n"
           "Content-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
}

}  // namespace

int main() {
    // 1. 非流式请求返回 JSON。
    {
        Harness harness(FakeBackend::Mode::Echo, 5000);

        Client client(harness.port());
        client.send_all(make_request(R"({"prompt":"hi","max_new_tokens":4})"));

        const std::string response = client.read_http_response();

        SERVING_CHECK(response.find("HTTP/1.1 200 OK") != std::string::npos);
        SERVING_CHECK(response.find("\"text\":\"hello world\"") != std::string::npos);
        SERVING_CHECK(response.find("\"generated_tokens\":2") != std::string::npos);
    }

    // 2. SSE 流式输出：逐个 token 事件 + done + chunked 终止块。
    {
        Harness harness(FakeBackend::Mode::Echo, 5000);

        Client client(harness.port());
        client.send_all(make_request(R"({"prompt":"hi","max_new_tokens":4,"stream":true})"));

        const std::string response = client.read_until("0\r\n\r\n");

        SERVING_CHECK(response.find("HTTP/1.1 200 OK") != std::string::npos);
        SERVING_CHECK(response.find("content-type: text/event-stream; charset=utf-8") != std::string::npos);
        SERVING_CHECK(response.find("transfer-encoding: chunked") != std::string::npos);

        std::size_t token_events = 0;
        std::size_t pos          = 0;

        while ((pos = response.find("event: token", pos)) != std::string::npos) {
            ++token_events;
            pos += 12;
        }

        SERVING_CHECK(token_events == 3);
        SERVING_CHECK(response.find("event: done") != std::string::npos);
        SERVING_CHECK(response.find("\"finish_reason\":\"stop\"") != std::string::npos);
        SERVING_CHECK(response.find("\"token\":\"你\"") != std::string::npos);
        SERVING_CHECK(response.find("\"token\":\"世界\"") != std::string::npos);
    }

    // 3. 请求超时：非流式返回 504，且推理被取消。
    {
        Harness harness(FakeBackend::Mode::Slow, 80);

        Client client(harness.port());

        const auto start = std::chrono::steady_clock::now();
        client.send_all(make_request(R"({"prompt":"hi","max_new_tokens":4})"));

        const std::string response = client.read_http_response(1500);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start);

        SERVING_CHECK(response.find("HTTP/1.1 504 Gateway Timeout") != std::string::npos);
        SERVING_CHECK(response.find("request timed out") != std::string::npos);
        SERVING_CHECK(elapsed.count() < 1000);
        SERVING_CHECK(harness.backend.cancelled() == 1);
    }

    // 4. 流式请求超时：返回 SSE error + done + 终止块。
    {
        Harness harness(FakeBackend::Mode::Slow, 80);

        Client client(harness.port());
        client.send_all(make_request(R"({"prompt":"hi","max_new_tokens":4,"stream":true})"));

        const std::string response = client.read_until("0\r\n\r\n", 1500);

        SERVING_CHECK(response.find("event: error") != std::string::npos);
        SERVING_CHECK(response.find("request timed out") != std::string::npos);
        SERVING_CHECK(response.find("\"finish_reason\":\"timeout\"") != std::string::npos);
    }

    // 5. 客户端断开触发取消。
    {
        Harness harness(FakeBackend::Mode::BlockUntilCancelled, 5000);

        Client client(harness.port());
        client.send_all(make_request(R"({"prompt":"hi","max_new_tokens":4})"));

        for (int i = 0; i < 100 && harness.backend.started() == 0; ++i) {
            std::this_thread::sleep_for(10ms);
        }

        SERVING_CHECK(harness.backend.started() == 1);

        client.close();

        for (int i = 0; i < 100 && harness.backend.cancelled() == 0; ++i) {
            std::this_thread::sleep_for(10ms);
        }

        SERVING_CHECK(harness.backend.cancelled() == 1);
    }

    // 6. 推理任务队列满返回 503。
    {
        Harness harness(FakeBackend::Mode::BlockUntilCancelled, 5000, 1, 8);

        Client c1(harness.port());
        c1.send_all(make_request(R"({"prompt":"one","max_new_tokens":4})"));

        for (int i = 0; i < 100 && harness.backend.started() == 0; ++i) {
            std::this_thread::sleep_for(10ms);
        }

        SERVING_CHECK(harness.backend.started() == 1);

        Client c2(harness.port());
        c2.send_all(make_request(R"({"prompt":"two","max_new_tokens":4})"));
        std::this_thread::sleep_for(30ms);

        Client c3(harness.port());
        c3.send_all(make_request(R"({"prompt":"three","max_new_tokens":4})"));

        const std::string response = c3.read_http_response(1000);
        SERVING_CHECK(response.find("HTTP/1.1 503 Service Unavailable") != std::string::npos);
        SERVING_CHECK(response.find("inference task queue is full") != std::string::npos);

        c1.close();
        c2.close();
        c3.close();
        std::this_thread::sleep_for(50ms);
    }

    // 7. 分帧错误返回 400 并关闭连接，而不是静默断开。
    {
        Harness harness(FakeBackend::Mode::Echo, 5000);

        Client client(harness.port());
        client.send_all(
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Length: abc\r\n"
            "\r\n");

        const std::string response = client.read_http_response(1500);
        SERVING_CHECK(response.find("HTTP/1.1 400 Bad Request") != std::string::npos);
        SERVING_CHECK(response.find("invalid Content-Length") != std::string::npos);
    }

    // 9. 慢客户端：输出达到高水位暂停、低水位恢复，不直接断开连接。
    {
        Harness harness(FakeBackend::Mode::Burst, 15000, 4, 4, 32 * 1024, 16 * 1024);

        Client client(harness.port(), 4096);
        client.send_all(make_request(R"({"prompt":"burst","max_new_tokens":1024,"stream":true})"));

        // 先不读取，让服务端输出缓冲区达到高水位进入暂停。
        std::this_thread::sleep_for(300ms);

        const std::string response = client.read_until("0\r\n\r\n", 15000);

        std::size_t token_events = 0;
        std::size_t pos          = 0;

        while ((pos = response.find("event: token", pos)) != std::string::npos) {
            ++token_events;
            pos += 12;
        }

        SERVING_CHECK(token_events == 1024);
        SERVING_CHECK(response.find("event: done") != std::string::npos);
        SERVING_CHECK(response.find("0\r\n\r\n") != std::string::npos);
    }

    std::cout << "Server integration test passed\n";
    return 0;
}
