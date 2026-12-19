# C++ LLM Inference Serving

基于固定版本 llama.cpp 的 CPU LLM 推理服务项目，复用已有 C++ 网络库实现 HTTP/SSE Serving，重点在请求生命周期管理、异步推理、超时/取消、三层背压和可复现的性能基线。

> 当前完成的是 **Phase 5（LLM Serving）** 的工程实现，**Recent Window 真实 KV Cache 集成已明确不做**，因此不包含压缩开关和压缩前后 A/B 对比。详细范围见下方“范围与已知限制”。

## 模块来源

项目严格区分自研、复用网络库和复用 llama.cpp 的部分：

| 模块 | 来源 | 说明 |
|---|---|---|
| Reactor / epoll / EventLoop / Connection / Buffer / FrameDecoder / TimerQueue | 复用 `network` 子模块（[Evolving_Cpp_Network_Library](https://github.com/Starrysky424/Evolving_Cpp_Network_Library)） | 本次在子模块内扩展了解码错误回调与网络输出高/低水位背压接口 |
| 模型加载、GGUF 解析、基础模型推理 | 复用 llama.cpp | 固定版本 `0.7.0-dev`，**未修改 llama.cpp 核心源码** |
| HTTP/1.1 有限解析、JSON 解析、SSE 流式响应 | 自己实现 | `serving/src/http_parser.cpp`、`json_parser.cpp`、`http.cpp`、`server.cpp` |
| Backend Adapter（`LlamaBackend`） | 自己实现 | 封装 llama.cpp 推理，支持逐 Token 回调与 UTF-8 字符边界整理 |
| Request 生命周期、RequestManager、AsyncEngine | 自己实现 | 六状态机、终态唯一、超时/取消、停服资源清理、单 Worker 异步推理 |
| 三层背压 | 自己实现（网络层配合） | 推理任务队列、推理结果队列、单连接网络输出高/低水位暂停与恢复 |
| 教学级推理核心模块（Phase 4） | 自己实现 | `inference/` 下的 Tensor、Attention、KV Cache、Sampler、Block Manager/Block Table、Top-K 策略及单测；Prefix Cache 尚未实现 |
| Benchmark 与实验记录 | 自己实现 | `serving/benchmark/` 下的后端基线工具与 HTTP/SSE 压测脚本、原始 CSV、实验记录 |

## 目录结构

```
serving/                    自研 Serving 实现
  include/serving/          头文件（Server、AsyncEngine、Request、HTTP/JSON Parser、UTF-8 等）
  src/                      实现
  tests/                    单元测试与集成测试（含真实模型测试）
  benchmark/                serving_bench、HTTP/SSE 压测脚本、实验数据与记录
network/                    网络库子模块（git submodule）
inference/                  Phase 4 教学级推理核心模块与单测
benchmark/ttft/             llama.cpp 自带 server 的参考脚本（非自研 Serving 实验）
docs/                       llama.cpp 原生文档
```

## 架构概览

```
客户端
  │ HTTP/1.1 (POST /v1/completions, 非流式 JSON / SSE)
  ▼
EventLoop 线程（network 子模块）
  ├─ HttpFrameDecoder 分帧 → HttpParser 语义解析 → JsonParser
  ├─ Server：创建 Request、提交 AsyncEngine、注册超时定时器
  ├─ 定时 drain_results：从有界结果队列取 Token/Completed 事件并发送 SSE/JSON
  └─ 连接关闭回调：按 RegistrationId 取消该连接关联请求
  ▼
AsyncEngine 有界任务队列（满返回 503）
  ▼
单 Worker 线程：串行操作共享 llama_context（LlamaBackend）
  ├─ Prefill / Decode / greedy 采样
  ├─ Utf8StreamDecoder 按完整 UTF-8 字符回调 Token
  └─ 在 decode 前后检查取消/超时/停服标志
  ▼
AsyncEngine 有界结果队列（满时 Worker 阻塞）
  ▼
EventLoop 定时器消费并写回连接
```

- 网络线程与推理线程分离，Worker 不直接访问 `Connection` 或网络 Buffer。
- 三层背压：
  1. 推理任务队列：`--task-queue-capacity`（默认 32），满则立即返回 503；
  2. 推理结果队列：`--result-queue-capacity`（默认 32），满则阻塞 Worker；
  3. 网络输出：达到高水位（`--output-high-watermark-bytes`，默认 2MB）暂停消费结果队列，从而阻塞 Worker；输出回落到低水位（`--output-low-watermark-bytes`，默认 1MB）以下后恢复发送，不直接断开连接。
- 请求状态：`Waiting / Running / Finished / Cancelled / Timeout / Error`，终态只到达一次，资源释放幂等；停服时 `AsyncEngine::stop()` + `RequestManager::shutdown()` 保证请求进入终态并释放资源。

## 构建

环境要求：Linux、支持 C++17 的 GCC/Clang、CMake、Make/Ninja；需要拉取 `network` 子模块。

```bash
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target serving_server serving_bench \
  serving_bounded_queue_test serving_async_engine_test \
  serving_utf8_stream_test serving_request_test serving_request_manager_test \
  serving_http_parser_test serving_json_parser_test serving_server_test \
  serving_real_model_test -j4
```

## 启动服务

```bash
./build/bin/serving_server /path/to/Qwen3.5-0.8B-Q8_0.gguf \
  --port 18080 --threads 4 --request-timeout-ms 30000
```

Serving 自有参数（其余参数透传给网络库）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--request-timeout-ms` | 30000 | 单请求超时时间，超时后非流式返回 504，流式发送 error + done(timeout) |
| `--task-queue-capacity` | 32 | 推理任务队列容量，满返回 503 |
| `--result-queue-capacity` | 32 | 推理结果队列容量 |
| `--output-high-watermark-bytes` | 2097152 | 单连接网络输出高水位（暂停阈值） |
| `--output-low-watermark-bytes` | 1048576 | 单连接网络输出低水位（恢复阈值） |
| `--port` / `--threads` 等 | 网络库默认 | 透传给 `network` 子模块 |

### 请求示例

非流式：

```bash
curl -s -X POST http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain how a transformer language model generates text.","max_new_tokens":64}'
```

响应：

```json
{"generated_tokens":64,"text":"..."}
```

SSE 流式：

```bash
curl -s -N -X POST http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain how a transformer language model generates text.","max_new_tokens":64,"stream":true}'
```

事件格式：

```
event: token
data: {"token":"..."}

event: done
data: {"finish_reason":"stop","generated_tokens":64}
```

### HTTP / SSE 支持范围

- 仅支持 `POST /v1/completions`，其他路径返回 404 JSON；
- HTTP/1.1 有限解析：Request Line、Header、基于 `Content-Length` 的固定长度 Body；Header 最大 32KB、Header 数量上限 100、Body 最大 8MB、JSON Body 最大 2MB；
- 支持分段到达、重复 `Content-Length` 拒绝、`Transfer-Encoding` 拒绝（501）、HTTP/1.1 强制 `Host`；
- 不支持 Chunked Request Body、HTTP Pipeline、Multipart、Expect/100-continue；
- JSON 字段：`prompt`（必填）、`max_new_tokens`（默认 128，上限 4096）、`stream`（默认 false）、`sampling`（`temperature/top_k/top_p/seed/greedy` 会解析和校验，但当前推理固定 greedy）；
- 分帧/协议解码错误通过 `network` 解码错误回调返回 400/413/431/501 JSON 响应后关闭连接；
- SSE 使用 HTTP Chunked 编码，Token 按完整 UTF-8 字符输出，跨 Token 的多字节字符会拼接，结束时丢弃不完整尾部字节；
- 超时：非流式返回 504 JSON；流式返回 `error`、`done`（`finish_reason: "timeout"`）和终止块。

## 测试

```bash
# 不设置 SERVING_TEST_MODEL 时，真实模型测试标记为 skipped（SKIP_RETURN_CODE=77）
ctest --test-dir build/serving --output-on-failure

# 运行包含真实 GGUF 模型的完整测试（非流式 + SSE）
SERVING_TEST_MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf \
  ctest --test-dir build/serving --output-on-failure
```

测试覆盖：

- `serving_bounded_queue_test`：有界队列容量、关闭语义；
- `serving_async_engine_test`：正常完成、Waiting 取消、流式 Token、运行中取消、队列满、停服终态；
- `serving_utf8_stream_test`：中文/emoji 跨 Token、末尾不完整字节、非法 UTF-8；
- `serving_request_test`：状态机、终态唯一、超时/取消/失败、幂等释放、参数校验；
- `serving_request_manager_test`：双向索引、按连接取消、终态清理、停服 shutdown；
- `serving_http_parser_test`：分段到达、限制、非法请求、Pipeline 残留、响应序列化；
- `serving_json_parser_test`：字段校验、范围限制、大小限制、结果序列化；
- `serving_server_test`：真实 EventLoop + Server 集成（非流式、SSE、超时、断开取消、503 背压、分帧错误 400、慢客户端高/低水位背压）；
- `serving_real_model_test`：真实 GGUF 模型非流式 + SSE 推理（需设置 `SERVING_TEST_MODEL`）。

## 实验记录

未压缩基线实验脚本、原始 CSV、结果汇总和指标定义见：

- [`serving/benchmark/README.md`](serving/benchmark/README.md)
- `serving/benchmark/data/serving_backend_baseline.csv`
- `serving/benchmark/data/serving_http_baseline.csv`

固定条件：`Qwen3.5-0.8B-Q8_0.gguf`、Release GCC 11.4.0、4 线程、`n_ctx=4096`、`n_batch=2048`、Prompt 10 tokens、warmup 1、repeat 5。

> 注意：`benchmark/ttft/serving_benchmark.py` 与根目录 `serving_benchmark_results.csv` 请求的是 llama.cpp 自带 server 的 `/v1/chat/completions:9931`，不是自研 `serving_server` 的实验数据，不应混用。

## 范围与已知限制

- **Recent Window 真实 KV Cache 集成已明确不做**：未修改 llama.cpp 核心，`serving/include/serving/kv_compression.hpp` 与 `serving/src/kv_compression.cpp` 仍是占位文件；没有压缩开关、压缩后 Decode 验证和压缩前后 A/B 对比。
- Top-K 策略接口未实现。
- 采样固定 greedy；JSON 中 `sampling` 参数虽解析但不生效。
- 单 Worker 串行推理，不支持多请求并发批处理；Prompt tokens 超过 `n_batch`（默认 2048）会直接报错。
- 不支持 Chunked Request Body / HTTP Pipeline / Multipart。
- 客户端发送请求后立即半关闭（FIN）按断开处理并取消请求。
- Phase 6 的 Prefix Caching、Block Manager 与 Serving 集成、Cache-aware Scheduler 尚未在 `serving/` 中实现；`inference/` 中保留 Phase 4 教学级模块。

更细的 Serving 实现说明见 [`serving/README.md`](serving/README.md)。
