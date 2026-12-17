
#pragma once

#include "EventLoop.h"
#include "serving/async_engine.hpp"
#include "serving/http_parser.hpp"
#include "serving/json_parser.hpp"
#include "serving/request_manager.hpp"

#include <chrono>
#include <cstddef>
#include <string>

namespace serving {

struct ServerConfig {
    AsyncEngineConfig engine;

    // 单条连接允许积压的最大网络输出字节数。
    std::size_t max_output_bytes = 2 * 1024 * 1024;

    // EventLoop 消费推理结果的轮询间隔。
    std::chrono::milliseconds result_poll_interval{ 5 };
};

class Server {
  public:
    Server(EventLoop & loop, InferenceBackend & backend, ServerConfig config = {});

    ~Server();

    Server(const Server &)             = delete;
    Server & operator=(const Server &) = delete;

  private:
    void on_message(Connection & connection, const std::string & raw_request);

    void on_connection_close(RegistrationId registration_id);

    void drain_results();

    bool send_response(RegistrationId registration_id, int status_code, const std::string & json);

    static std::string make_error_json(const std::string & message);

  private:
    EventLoop & loop_;

    ServerConfig config_;

    HttpParser http_parser_;
    JsonParser json_parser_;

    RequestManager request_manager_;

    AsyncEngine async_engine_;

    TimerQueue::TimerId result_timer_id_{ 0 };
};

}  // namespace serving
