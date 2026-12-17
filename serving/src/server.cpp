
#include "serving/server.hpp"

#include "Connection.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace serving {

Server::Server(EventLoop & loop, InferenceBackend & backend, ServerConfig config) :
    loop_(loop),
    config_(config),
    async_engine_(backend, config.engine) {
    if (config_.max_output_bytes == 0) {
        throw std::invalid_argument("max_output_bytes must be greater than zero");
    }

    if (config_.result_poll_interval.count() <= 0) {
        throw std::invalid_argument("result_poll_interval must be positive");
    }

    // EventLoop 在构造阶段允许配置 Decoder 和回调。
    loop_.setDecoder(std::make_unique<HttpFrameDecoder>());

    loop_.set_message_callback(
        [this](Connection & connection, const std::string & message) { on_message(connection, message); });

    loop_.set_connection_close_callback(
        [this](RegistrationId registration_id) { on_connection_close(registration_id); });

    // 由 EventLoop 定期消费有界结果队列。
    // 不从 Worker 向无界 queueInLoop() 无限投递结果。
    result_timer_id_ = loop_.runEvery(config_.result_poll_interval, [this] { drain_results(); });
}

Server::~Server() {
    // Server 应在 EventLoop::run() 返回后销毁。
    // 此时 EventLoop 已经停止处理网络事件和定时器。
    //
    // stop() 会关闭队列并等待 Worker 退出。
    async_engine_.stop();
}

void Server::on_message(Connection & connection, const std::string & raw_request) {
    // 从 EventLoop 查询连接当前的 RegistrationId。
    // 不使用 fd 作为异步请求身份。
    const auto registration_id = loop_.getConnectionRegistrationId(connection.fd());

    if (!registration_id.has_value()) {
        return;
    }

    try {
        const HttpRequest http_request = http_parser_.parse(raw_request);

        if (http_request.method != "POST" || http_request.target != "/v1/completions") {
            send_response(*registration_id, 404, make_error_json("endpoint not found"));
            return;
        }

        const InferenceRequest input = json_parser_.parse(http_request);

        // 当前 Backend 返回完整结果，不支持 SSE Token 流。
        // 明确拒绝 stream=true，避免返回与请求语义不符的普通 JSON。
        if (input.stream) {
            send_response(*registration_id, 501, make_error_json("streaming response is not implemented"));
            return;
        }

        auto request = request_manager_.create(*registration_id, input);

        // 独立的有界 Inference Task Queue。
        // 队列满时拒绝请求，不阻塞 EventLoop。
        if (!async_engine_.submit(request)) {
            request->try_fail(503, "inference task queue is full");

            send_response(*registration_id, 503, make_error_json("inference task queue is full"));

            request_manager_.erase_terminal(request->id());
        }

    } catch (const HttpParseError & error) {
        send_response(*registration_id, error.status_code(), make_error_json(error.what()));

    } catch (const RequestError & error) {
        send_response(*registration_id, error.status_code(), make_error_json(error.what()));

    } catch (const std::exception & error) {
        send_response(*registration_id, 500, make_error_json(error.what()));
    }
}

void Server::on_connection_close(RegistrationId registration_id) {
    // 连接关闭时取消该连接的全部 Waiting/Running 请求。
    // RequestManager 内部按 RegistrationId 查找，不使用 fd。
    request_manager_.cancel_by_connection(registration_id);
}

void Server::drain_results() {
    while (true) {
        auto completion = async_engine_.try_pop_result();

        if (!completion.has_value()) {
            break;
        }

        const auto & request = completion->request;

        if (!request) {
            continue;
        }

        const RequestState state = request->state();

        if (state == RequestState::Finished) {
            const auto result = request->result();

            if (result.has_value()) {
                const std::string json = serialize_inference_result_json(*result);

                send_response(request->registration_id(), 200, json);
            }

        } else if (state == RequestState::Error) {
            const std::string message = request->error_message();

            const int status_code = request->status_code() > 0 ? request->status_code() : 500;

            send_response(request->registration_id(), status_code, make_error_json(message));

        } else if (state == RequestState::Cancelled || state == RequestState::Timeout) {
            // 请求已经取消或超时，不交付结果。
        }

        // 只有终态请求才能释放资源并移除索引。
        request_manager_.erase_terminal(request->id());
    }
}

bool Server::send_response(RegistrationId registration_id, int status_code, const std::string & json) {
    HttpResponse response(status_code);

    response.set_json_body(json);
    response.set_header("connection", "keep-alive");

    const std::string wire_data = response.serialize();

    // 所有 Connection / Buffer 操作都由 EventLoop 完成。
    // 输出 Buffer 超出上限时，网络库会关闭该连接。
    return loop_.sendByRegistrationId(registration_id, wire_data, config_.max_output_bytes);
}

std::string Server::make_error_json(const std::string & message) {
    nlohmann::json json;
    json["error"] = message;

    return json.dump();
}

}  // namespace serving
