
#pragma once

#include "EventLoop.h"
#include "serving/async_engine.hpp"
#include "serving/http_parser.hpp"
#include "serving/json_parser.hpp"
#include "serving/request_manager.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace serving {

struct ServerConfig {
    AsyncEngineConfig engine;

    // 单条连接网络输出高水位：达到后暂停发送 Token，不关闭连接。
    std::size_t max_output_bytes = 2 * 1024 * 1024;

    // 单条连接网络输出低水位：回落到该值以下后恢复发送。
    std::size_t output_low_watermark = 1 * 1024 * 1024;

    // EventLoop 消费推理事件的轮询间隔。
    std::chrono::milliseconds result_poll_interval{ 5 };

    // 单个请求从提交到终态的最大允许时间。
    std::chrono::milliseconds request_timeout{ 30000 };
};

class Server {
  public:
    Server(EventLoop & loop, InferenceBackend & backend, ServerConfig config = {});

    ~Server();

    Server(const Server &)             = delete;
    Server & operator=(const Server &) = delete;

  private:
    void on_message(Connection & connection, const std::string & raw_request);

    void on_decode_error(Connection & connection, const std::exception_ptr & error);

    void on_connection_close(RegistrationId registration_id);

    void drain_results();

    void schedule_timeout(const std::shared_ptr<Request> & request);

    void cancel_timeout(RequestId request_id);

    // 发送数据；达到网络输出高水位时缓存在 Serving 侧等待恢复回调。
    bool enqueue_output(RegistrationId registration_id, const std::string & data);

    void on_write_resume(RegistrationId registration_id);

    // 普通 JSON 响应。
    bool send_response(RegistrationId registration_id, int status_code, const std::string & json);

    // SSE 响应头。
    bool send_sse_headers(RegistrationId registration_id);

    // 发送一个 SSE 事件。
    bool send_sse_event(RegistrationId registration_id, const std::string & event_name, const std::string & json_data);

    // 结束 HTTP Chunked 响应。
    bool send_sse_terminator(RegistrationId registration_id);

    // 将一段数据封装为 HTTP Chunk。
    static std::string encode_http_chunk(const std::string & data);

    static std::string make_error_json(const std::string & message);

  private:
    EventLoop & loop_;

    ServerConfig config_;

    HttpParser http_parser_;
    JsonParser json_parser_;

    RequestManager request_manager_;

    AsyncEngine async_engine_;

    TimerQueue::TimerId result_timer_id_{ 0 };

    std::unordered_map<RequestId, TimerQueue::TimerId> request_timers_;

    struct PendingOutput {
        std::deque<std::string> chunks;
        std::size_t             bytes = 0;
    };

    // RegistrationId -> 因高水位暂未写入网络层的待发送数据。
    std::unordered_map<RegistrationId, PendingOutput> pending_output_;

    // 当前处于输出暂停状态的连接。
    std::unordered_set<RegistrationId> paused_output_;
};

}  // namespace serving
