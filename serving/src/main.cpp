
#include "Config.h"
#include "EventLoop.h"
#include "serving/llama_backend.hpp"
#include "serving/server.hpp"

#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: serving_server <model.gguf> "
                      << "[--request-timeout-ms N] "
                      << "[--task-queue-capacity N] "
                      << "[--result-queue-capacity N] "
                      << "[--output-high-watermark-bytes N] "
                      << "[--output-low-watermark-bytes N] "
                      << "[network options]\n";

            return 1;
        }

        const std::string model_path = argv[1];

        serving::LlamaBackendConfig backend_config;
        backend_config.n_ctx     = 4096;
        backend_config.n_batch   = 2048;
        backend_config.n_threads = 4;

        serving::ServerConfig server_config;
        server_config.engine.task_queue_capacity   = 32;
        server_config.engine.result_queue_capacity = 32;
        server_config.max_output_bytes             = 2 * 1024 * 1024;
        server_config.output_low_watermark         = 1 * 1024 * 1024;
        server_config.result_poll_interval         = std::chrono::milliseconds(5);
        server_config.request_timeout              = std::chrono::milliseconds(30000);

        // 将模型路径和 Serving 自有参数从网络库参数中剔除。
        std::vector<char *> network_argv;
        network_argv.reserve(static_cast<std::size_t>(argc));

        network_argv.push_back(argv[0]);

        auto require_value = [&](int & index, const char * flag) -> const char * {
            if (index + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }

            return argv[++index];
        };

        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];

            if (arg == "--request-timeout-ms") {
                const long long value = std::stoll(require_value(i, arg.c_str()));

                if (value <= 0) {
                    throw std::invalid_argument("--request-timeout-ms must be positive");
                }

                server_config.request_timeout = std::chrono::milliseconds(value);
            } else if (arg == "--task-queue-capacity") {
                const long long value = std::stoll(require_value(i, arg.c_str()));

                if (value <= 0) {
                    throw std::invalid_argument("--task-queue-capacity must be positive");
                }

                server_config.engine.task_queue_capacity = static_cast<std::size_t>(value);
            } else if (arg == "--result-queue-capacity") {
                const long long value = std::stoll(require_value(i, arg.c_str()));

                if (value <= 0) {
                    throw std::invalid_argument("--result-queue-capacity must be positive");
                }

                server_config.engine.result_queue_capacity = static_cast<std::size_t>(value);
            } else if (arg == "--output-high-watermark-bytes") {
                const long long value = std::stoll(require_value(i, arg.c_str()));

                if (value <= 0) {
                    throw std::invalid_argument("--output-high-watermark-bytes must be positive");
                }

                server_config.max_output_bytes = static_cast<std::size_t>(value);
            } else if (arg == "--output-low-watermark-bytes") {
                const long long value = std::stoll(require_value(i, arg.c_str()));

                if (value <= 0) {
                    throw std::invalid_argument("--output-low-watermark-bytes must be positive");
                }

                server_config.output_low_watermark = static_cast<std::size_t>(value);
            } else {
                network_argv.push_back(argv[i]);
            }
        }

        const int network_argc = static_cast<int>(network_argv.size());

        // 网络库配置。
        Config network_config;
        network_config.init(network_argc, network_argv.data());

        // 初始化真实 llama.cpp Backend。
        serving::LlamaBackend backend;

        backend.load(model_path, backend_config);

        // 创建 EventLoop。
        EventLoop loop(network_config);

        // Server 必须在 EventLoop::run() 前创建。
        // Server 析构发生在 run() 返回之后。
        serving::Server server(loop, backend, server_config);

        std::cout << "LLM Serving started\n"
                  << "Endpoint: http://127.0.0.1:" << network_config.port << "/v1/completions\n";

        loop.run();

        return 0;

    } catch (const std::exception & error) {
        std::cerr << "Serving startup failed: " << error.what() << '\n';

        return 1;
    }
}
