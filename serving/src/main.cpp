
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
                      << "[network options]\n";

            return 1;
        }

        const std::string model_path = argv[1];

        // 将模型路径从网络库参数中剔除。
        std::vector<char *> network_argv;
        network_argv.reserve(static_cast<std::size_t>(argc));

        network_argv.push_back(argv[0]);

        for (int i = 2; i < argc; ++i) {
            network_argv.push_back(argv[i]);
        }

        const int network_argc = static_cast<int>(network_argv.size());

        // 网络库配置。
        Config network_config;
        network_config.init(network_argc, network_argv.data());

        // 初始化真实 llama.cpp Backend。
        serving::LlamaBackend backend;

        serving::LlamaBackendConfig backend_config;
        backend_config.n_ctx     = 4096;
        backend_config.n_batch   = 2048;
        backend_config.n_threads = 4;

        backend.load(model_path, backend_config);

        // 创建 EventLoop。
        EventLoop loop(network_config);

        serving::ServerConfig server_config;
        server_config.engine.task_queue_capacity   = 32;
        server_config.engine.result_queue_capacity = 32;
        server_config.max_output_bytes             = 2 * 1024 * 1024;
        server_config.result_poll_interval         = std::chrono::milliseconds(5);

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
