# Serving 模块说明

## 当前实现范围

- 基于 `network` 子模块（Reactor / epoll / EventLoop / Connection / RegistrationId）实现 HTTP/1.1 有限解析与 `/v1/completions` 接口。
- 支持非流式 JSON 响应与 SSE 流式响应（HTTP Chunked）。
- 网络线程（EventLoop）与推理执行线程（AsyncEngine 单 Worker）分离，共享 `llama_context` 仅由 Worker 串行访问。
- 请求状态机：`Waiting / Running / Finished / Cancelled / Timeout / Error`，终态只到达一次，资源释放幂等。
- 支持请求超时（`--request-timeout-ms`，默认 30000ms）、客户端断开取消、三层有界背压：
  - 推理任务队列（满返回 503）
  - 推理结果队列（满时 Worker 阻塞等待消费）
  - 单连接网络输出上限（`max_output_bytes`，超限由网络库关闭慢连接并触发取消）
- 流式输出按完整 UTF-8 字符回调，跨 Token 的多字节字符会被拼接；结束时丢弃不完整的尾部字节。
- 网络层解码错误（非法 Content-Length、超限等）通过回调交给 Serving 返回对应 4xx 响应后再关闭连接。

## 尚未完成

- **Recent Window 真实 KV Cache 集成未实现**：按要求本次只修改 `serving/` 与 `network/`，未改动 llama.cpp 核心。当前 `kv_compression.hpp/cpp` 仍为占位文件，`LlamaBackend` 每个请求开始前调用 `llama_memory_clear`，不存在压缩开关与 A/B 路径。
- `Top-K` 策略接口未实现。
- 采样参数虽被 JSON Parser 解析与校验，但 `LlamaBackend` 当前固定使用 greedy sampling。
- 不支持 Chunked Request Body / HTTP Pipeline / Multipart（按设计第一版不支持）。
- 客户端发送请求后立即半关闭（FIN）会被视为断开并取消请求；这是为保证“客户端断开及时取消”的取舍。

## 构建与测试

```bash
cmake --build build --target serving_server serving_bench \
  serving_bounded_queue_test serving_async_engine_test \
  serving_utf8_stream_test serving_request_test serving_request_manager_test \
  serving_http_parser_test serving_json_parser_test serving_server_test -j4

ctest --test-dir build/serving --output-on-failure
```

启动服务：

```bash
./build/bin/serving_server <model.gguf> --port 8080 --threads 4 --request-timeout-ms 30000
```

## network 子模块改动

- `network/include/Connection.h`、`network/src/Connection.cpp`：新增解码错误回调与 `decodeFailed()`，分帧/协议解码异常不再静默断连。
- `network/include/EventLoop.h`、`network/src/EventLoop.cpp`：新增 `set_decode_error_callback` 并透传给新连接；解码错误响应写完后关闭连接。
