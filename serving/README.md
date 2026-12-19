# Serving 模块说明

## 当前实现范围

- 基于 `network` 子模块（Reactor / epoll / EventLoop / Connection / RegistrationId）实现 HTTP/1.1 有限解析与 `/v1/completions` 接口。
- 支持非流式 JSON 响应与 SSE 流式响应（HTTP Chunked）。
- 网络线程（EventLoop）与推理执行线程（AsyncEngine 单 Worker）分离，共享 `llama_context` 仅由 Worker 串行访问。
- 请求状态机：`Waiting / Running / Finished / Cancelled / Timeout / Error`，终态只到达一次，资源释放幂等。
- 支持请求超时（`--request-timeout-ms`，默认 30000ms）、客户端断开取消、三层有界背压：
  - 推理任务队列（满返回 503）
  - 推理结果队列（满时 Worker 阻塞等待消费）
  - 单连接网络输出高/低水位背压：输出达到高水位（`--output-high-watermark-bytes`，默认 2MB）时暂停消费结果队列，从而通过有界结果队列阻塞 Worker；输出回落到低水位（`--output-low-watermark-bytes`，默认 1MB）以下后触发恢复回调继续发送。不再在超限时直接断开连接，仅当 Serving 侧暂存数据也达到上限的极端慢客户端才关闭连接。
- 停服清理：`AsyncEngine::stop()` 取消在途与排队请求；`Server` 析构时消费剩余完成事件并调用 `RequestManager::shutdown()`，保证所有请求进入终态、释放资源并清空索引。
- 流式输出按完整 UTF-8 字符回调，跨 Token 的多字节字符会被拼接；结束时丢弃不完整的尾部字节。
- 网络层解码错误（非法 Content-Length、超限等）通过回调交给 Serving 返回对应 4xx 响应后再关闭连接。

## 范围说明（明确不做）

- **Recent Window 真实 KV Cache 集成已明确不做**：本次只修改 `serving/` 与 `network/`，未改动 llama.cpp 核心。`kv_compression.hpp/cpp` 仍为占位文件，`LlamaBackend` 每个请求开始前调用 `llama_memory_clear`，不存在压缩开关与 A/B 路径。
- `Top-K` 策略接口未实现。
- 采样参数虽被 JSON Parser 解析与校验，但 `LlamaBackend` 当前固定使用 greedy sampling。
- 不支持 Chunked Request Body / HTTP Pipeline / Multipart（按设计第一版不支持）。
- 客户端发送请求后立即半关闭（FIN）会被视为断开并取消请求；这是为保证“客户端断开及时取消”的取舍。

## 实验记录

未压缩基线实验脚本、原始 CSV 与结果汇总见 [`benchmark/README.md`](benchmark/README.md)。

## 构建与测试

```bash
cmake --build build --target serving_server serving_bench \
  serving_bounded_queue_test serving_async_engine_test \
  serving_utf8_stream_test serving_request_test serving_request_manager_test \
  serving_http_parser_test serving_json_parser_test serving_server_test \
  serving_real_model_test -j4

# 不设置 SERVING_TEST_MODEL 时真实模型测试会被跳过（SKIP_RETURN_CODE=77）
ctest --test-dir build/serving --output-on-failure

# 运行真实 GGUF 模型的非流式 + SSE 测试
SERVING_TEST_MODEL=/path/to/model.gguf ctest --test-dir build/serving --output-on-failure
```

启动服务：

```bash
./build/bin/serving_server <model.gguf> --port 8080 --threads 4 --request-timeout-ms 30000
```

## network 子模块改动

- `network/include/Connection.h`、`network/src/Connection.cpp`：新增解码错误回调与 `decodeFailed()`，分帧/协议解码异常不再静默断连；新增输出高低水位与暂停状态。
- `network/include/EventLoop.h`、`network/src/EventLoop.cpp`：新增 `set_decode_error_callback` 并透传给新连接；解码错误响应写完后关闭连接；`sendByRegistrationId` 改为返回 `SendResult`（`Ok / NotFound / Backpressure / Failed`），高水位返回 `Backpressure` 不关连接，低水位触发 `WriteResumeCallback`；新增 `closeConnection`。
