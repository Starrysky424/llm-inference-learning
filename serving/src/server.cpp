
#include "serving/server.hpp"

#include "Connection.h"

#include <charconv>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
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

    if (config_.request_timeout.count() <= 0) {
        throw std::invalid_argument("request_timeout must be positive");
    }

    loop_.setDecoder(std::make_unique<HttpFrameDecoder>());

    loop_.set_message_callback(
        [this](Connection & connection, const std::string & message) { on_message(connection, message); });

    loop_.set_decode_error_callback([this](Connection & connection, const std::exception_ptr & error) {
        on_decode_error(connection, error);
    });

    loop_.set_connection_close_callback(
        [this](RegistrationId registration_id) { on_connection_close(registration_id); });

    // EventLoop 定时消费有界结果队列。
    // Worker 不直接操作 Connection 和网络 Buffer。
    result_timer_id_ = loop_.runEvery(config_.result_poll_interval, [this] { drain_results(); });
}

Server::~Server() {
    // Server 应在 EventLoop::run() 返回后销毁。
    async_engine_.stop();
}

void Server::on_message(Connection & connection, const std::string & raw_request) {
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

        auto request = request_manager_.create(*registration_id, input);

        // 先提交推理任务。
        // 如果任务队列已满，仍然可以返回普通 HTTP 503。
        if (!async_engine_.submit(request)) {
            request->try_fail(503, "inference task queue is full");

            send_response(*registration_id, 503, make_error_json("inference task queue is full"));

            request_manager_.erase_terminal(request->id());

            return;
        }

        schedule_timeout(request);

        // 非流式请求：等待完整结果，最终返回 JSON。
        if (!input.stream) {
            return;
        }

        // 流式请求：提交成功后先发送 SSE 响应头。
        //
        // Worker 产生的 Token 先进入有界结果队列。
        // EventLoop 只有在本次消息回调结束后才会继续执行定时器，
        // 因此不会在 SSE Header 之前发送 Token。
        if (!send_sse_headers(*registration_id)) {
            request->try_cancel();
        }

    } catch (const HttpParseError & error) {
        send_response(*registration_id, error.status_code(), make_error_json(error.what()));

    } catch (const RequestError & error) {
        send_response(*registration_id, error.status_code(), make_error_json(error.what()));

    } catch (const std::exception & error) {
        send_response(*registration_id, 500, make_error_json(error.what()));
    }
}

void Server::on_decode_error(Connection & connection, const std::exception_ptr & error) {
    const auto registration_id = loop_.getConnectionRegistrationId(connection.fd());

    if (!registration_id.has_value()) {
        return;
    }

    int         status_code = 400;
    std::string message     = "malformed HTTP request";

    if (error) {
        try {
            std::rethrow_exception(error);
        } catch (const HttpParseError & parse_error) {
            status_code = parse_error.status_code();
            message     = parse_error.what();
        } catch (const std::exception & std_error) {
            message = std_error.what();
        } catch (...) {
        }
    }

    // 网络层会在错误响应写完后关闭该连接。
    send_response(*registration_id, status_code, make_error_json(message));
}

void Server::on_connection_close(RegistrationId registration_id) {
    // 客户端断开时，取消该连接关联的全部非终态请求。
    const auto requests = request_manager_.find_by_connection(registration_id);

    for (const auto & request : requests) {
        cancel_timeout(request->id());
    }

    request_manager_.cancel_by_connection(registration_id);
}

void Server::schedule_timeout(const std::shared_ptr<Request> & request) {
    const RequestId request_id = request->id();

    std::weak_ptr<Request> weak_request = request;

    const auto timer_id = loop_.runAfter(config_.request_timeout, [this, request_id, weak_request] {
        request_timers_.erase(request_id);

        if (auto req = weak_request.lock()) {
            req->try_timeout();
        }
    });

    request_timers_[request_id] = timer_id;
}

void Server::cancel_timeout(RequestId request_id) {
    const auto it = request_timers_.find(request_id);

    if (it == request_timers_.end()) {
        return;
    }

    const TimerQueue::TimerId timer_id = it->second;

    request_timers_.erase(it);
    loop_.cancelTimer(timer_id);
}

void Server::drain_results() {
    while (true) {
        auto event = async_engine_.try_pop_result();

        if (!event.has_value()) {
            break;
        }

        const auto & request = event->request;

        if (!request) {
            continue;
        }

        const RequestState state = request->state();

        // ------------------------------------------------
        // Token 事件
        // ------------------------------------------------

        if (event->type == InferenceEventType::Token) {
            // 连接关闭或超时后不再发送 Token。
            //
            // Error / Finished 状态下仍可能存在尚未消费的 Token，
            // 因为 Worker 可能已经完成推理，而事件仍在队列中。
            if (state == RequestState::Cancelled || state == RequestState::Timeout) {
                continue;
            }

            nlohmann::json payload;

            payload["token"] = event->token;

            if (!send_sse_event(request->registration_id(), "token", payload.dump())) {
                // 发送失败（连接已关闭或输出窗口超限）时取消请求，
                // 避免继续消费并丢弃后续 Token。
                request->try_cancel();
            }

            continue;
        }

        // ------------------------------------------------
        // Completed 事件
        // ------------------------------------------------

        const auto input = request->input();

        const bool streaming = input.has_value() && input->stream;

        if (state == RequestState::Finished) {
            const auto result = request->result();

            if (result.has_value()) {
                if (streaming) {
                    nlohmann::json payload;

                    payload["finish_reason"]    = "stop";
                    payload["generated_tokens"] = result->generated_tokens;

                    // 通知客户端生成完成。
                    if (send_sse_event(request->registration_id(), "done", payload.dump())) {
                        send_sse_terminator(request->registration_id());
                    }

                } else {
                    // 非流式接口保持原有 JSON 行为。
                    const std::string json = serialize_inference_result_json(*result);

                    send_response(request->registration_id(), 200, json);
                }
            }

        } else if (state == RequestState::Error) {
            const std::string message = request->error_message();

            if (streaming) {
                nlohmann::json error_payload;

                error_payload["error"] = message;

                if (send_sse_event(request->registration_id(), "error", error_payload.dump())) {
                    nlohmann::json done_payload;

                    done_payload["finish_reason"] = "error";

                    if (send_sse_event(request->registration_id(), "done", done_payload.dump())) {
                        send_sse_terminator(request->registration_id());
                    }
                }

            } else {
                const int status_code = request->status_code() > 0 ? request->status_code() : 500;

                send_response(request->registration_id(), status_code, make_error_json(message));
            }

        } else if (state == RequestState::Timeout) {
            if (streaming) {
                nlohmann::json payload;

                payload["error"] = "request timed out";

                if (send_sse_event(request->registration_id(), "error", payload.dump())) {
                    nlohmann::json done_payload;

                    done_payload["finish_reason"] = "timeout";

                    if (send_sse_event(request->registration_id(), "done", done_payload.dump())) {
                        send_sse_terminator(request->registration_id());
                    }
                }
            } else {
                send_response(request->registration_id(), 504, make_error_json("request timed out"));
            }
        }

        // Cancelled 请求通常是客户端已经断开，
        // 不再尝试向客户端发送响应。

        // 只有终态请求才能释放资源并删除索引。
        cancel_timeout(request->id());
        request_manager_.erase_terminal(request->id());
    }
}

bool Server::send_response(RegistrationId registration_id, int status_code, const std::string & json) {
    HttpResponse response(status_code);

    response.set_json_body(json);

    response.set_header("connection", "keep-alive");

    const std::string wire_data = response.serialize();

    return loop_.sendByRegistrationId(registration_id, wire_data, config_.max_output_bytes);
}

bool Server::send_sse_headers(RegistrationId registration_id) {
    HttpResponse response(200);

    response.set_header("content-type", "text/event-stream; charset=utf-8");

    response.set_header("cache-control", "no-cache");

    response.set_header("connection", "keep-alive");

    response.set_header("transfer-encoding", "chunked");

    response.set_header("x-accel-buffering", "no");

    // serialize_head() 不会添加 Content-Length。
    const std::string wire_data = response.serialize_head();

    return loop_.sendByRegistrationId(registration_id, wire_data, config_.max_output_bytes);
}

std::string Server::encode_http_chunk(const std::string & data) {
    if (data.empty()) {
        return {};
    }

    char size_buffer[sizeof(std::size_t) * 2 + 1];

    const auto result = std::to_chars(size_buffer, size_buffer + sizeof(size_buffer), data.size(), 16);

    if (result.ec != std::errc{}) {
        throw std::runtime_error("failed to encode HTTP chunk size");
    }

    std::string output(size_buffer, result.ptr);

    output += "\r\n";

    output.append(data.data(), data.size());

    output += "\r\n";

    return output;
}

bool Server::send_sse_event(RegistrationId      registration_id,
                            const std::string & event_name,
                            const std::string & json_data) {
    std::string event;

    event += "event: ";
    event += event_name;
    event += "\n";

    event += "data: ";
    event += json_data;
    event += "\n\n";

    const std::string wire_data = encode_http_chunk(event);

    return loop_.sendByRegistrationId(registration_id, wire_data, config_.max_output_bytes);
}

bool Server::send_sse_terminator(RegistrationId registration_id) {
    // HTTP/1.1 Chunked Encoding 的终止块。
    static const std::string terminator = "0\r\n\r\n";

    return loop_.sendByRegistrationId(registration_id, terminator, config_.max_output_bytes);
}

std::string Server::make_error_json(const std::string & message) {
    nlohmann::json json;

    json["error"] = message;

    return json.dump();
}

}  // namespace serving
