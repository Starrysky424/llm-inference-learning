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

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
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
    explicit Client(int port) {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        SERVING_CHECK(fd_ >= 0);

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

    ~Client() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    void send_all(const std::string & data) {
        std::size_t sent = 0;

        while (sent < data.size()) {
            const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            SERVING_CHECK(n > 0);
            sent += static_cast<std::size_t>(n);
        }
    }

    std::string read_until(const std::string & marker, int timeout_ms = 60000) {
        std::string output;
        const auto  deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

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
            pfd.fd     = fd_;
            pfd.events = POLLIN;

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

    std::string read_http_response(int timeout_ms = 60000) {
        const std::string headers = read_until("\r\n\r\n", timeout_ms);
        const auto        header_end = headers.find("\r\n\r\n");

        if (header_end == std::string::npos) {
            return headers;
        }

        std::string lower = headers.substr(0, header_end);
        for (char & ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }

        std::size_t content_length = 0;
        const auto  length_pos     = lower.find("content-length:");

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

  private:
    int fd_{ -1 };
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
    const char * model_path = std::getenv("SERVING_TEST_MODEL");

    if (model_path == nullptr || model_path[0] == '\0') {
        std::cout << "SERVING_TEST_MODEL not set, skipping real model test\n";
        return 77;
    }

    const int port = pick_free_port();

    Config network_config;
    network_config.port             = port;
    network_config.thread_count     = 1;
    network_config.backlog          = 16;
    network_config.max_events       = 1024;
    network_config.epoll_timeout_ms = 10;
    network_config.recv_buffer_size = 65536;

    serving::LlamaBackend backend;

    serving::LlamaBackendConfig backend_config;
    backend_config.n_ctx     = 1024;
    backend_config.n_batch   = 512;
    backend_config.n_threads = 4;

    backend.load(model_path, backend_config);

    EventLoop loop(network_config);

    serving::ServerConfig server_config;
    server_config.engine.task_queue_capacity   = 4;
    server_config.engine.result_queue_capacity = 32;
    server_config.max_output_bytes             = 1024 * 1024;
    server_config.output_low_watermark         = 512 * 1024;
    server_config.result_poll_interval         = 5ms;
    server_config.request_timeout              = 120000ms;

    serving::Server server(loop, backend, server_config);

    std::thread loop_thread([&loop] { loop.run(); });
    std::this_thread::sleep_for(50ms);

    // 1. 非流式真实模型推理。
    {
        Client client(port);
        client.send_all(make_request(R"({"prompt":"用一句话解释什么是KV Cache。","max_new_tokens":8})"));

        const std::string response = client.read_http_response();

        SERVING_CHECK(response.find("HTTP/1.1 200 OK") != std::string::npos);
        SERVING_CHECK(response.find("\"text\":") != std::string::npos);
        SERVING_CHECK(response.find("\"generated_tokens\":") != std::string::npos);
    }

    // 2. SSE 流式真实模型推理。
    {
        Client client(port);
        client.send_all(make_request(
            R"({"prompt":"用一句话解释什么是KV Cache。","max_new_tokens":8,"stream":true})"));

        const std::string response = client.read_until("0\r\n\r\n", 60000);

        SERVING_CHECK(response.find("HTTP/1.1 200 OK") != std::string::npos);
        SERVING_CHECK(response.find("content-type: text/event-stream; charset=utf-8") != std::string::npos);
        SERVING_CHECK(response.find("event: token") != std::string::npos);
        SERVING_CHECK(response.find("event: done") != std::string::npos);
        SERVING_CHECK(response.find("\"finish_reason\":\"stop\"") != std::string::npos);
        SERVING_CHECK(response.find("0\r\n\r\n") != std::string::npos);
    }

    loop.stop();
    loop_thread.join();

    std::cout << "Real model test passed\n";
    return 0;
}
