# Serving 基线实验记录（未压缩）

## 1. 实验范围

- 本记录只覆盖**未压缩基线**：`LlamaBackend` 直调基线，以及自研 `serving_server` 的 HTTP 非流式 / SSE 流式基线。
- **Recent Window 真实 KV Cache 集成已明确不做**，因此不包含压缩开关、压缩前后 A/B 对比和压缩后 Decode 验证；`kv_compression` 仍为占位。
- 采样固定为 greedy；单 Worker 串行推理。

## 2. 固定环境与配置

| 项目 | 值 |
|---|---|
| 模型 | `Qwen3.5-0.8B-Q8_0.gguf`（GGUF，Q8_0） |
| llama.cpp 版本 | `0.7.0-dev`（未修改核心源码） |
| 代码提交 | `d0caf33e2391`（HTTP 实验时工作区有未提交实验脚本，CSV 中 `dirty=true`） |
| 构建 | Release，GCC 11.4.0，Unix Makefiles |
| CPU 线程 | 4 |
| `n_ctx` / `n_batch` | 4096 / 2048 |
| Prompt | `Explain how a transformer language model generates text.`（10 tokens） |
| 输出长度 | 64 / 128 / 256 tokens |
| 预热 / 重复 | warmup 1 次，正式 5 次 |
| 测试环境 | Ubuntu 虚拟机，4 vCPU（Intel i5-1155G7），CPU 推理 |

> 说明：最初使用中文 Prompt 时模型在 47 tokens 处输出 EOG，导致 64/128/256 实际生成长度都为 47，无法对比不同输出长度，因此改用与 `serving_bench` 默认一致的英文 Prompt 重新采集。

## 3. 指标定义

- **TTFT**：从发送请求到收到第一个 `event: token` 的时间（直调基线为 prefill 后首个 token 输出）。
- **TPOT**：`(最后一个 token 时间 - 第一个 token 时间) / (generated_tokens - 1)`。
- **E2E**：从发送请求到收到完整响应的总时间（非流式只能测 E2E，TTFT/TPOT 记为 `-`）。
- **Tokens/s**：`generated_tokens / E2E 秒数`。
- **Peak RSS**：`serving_bench` 通过 `getrusage(RUSAGE_SELF)` 记录的进程峰值内存（含模型加载、Context 和推理）。

## 4. 运行命令

```bash
# 后端直调基线（对 64 / 128 / 256 分别运行）
MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf
for T in 64 128 256; do
  ./build/bin/serving_bench --model "$MODEL" --tokens $T --warmup 1 --repeat 5 \
    --csv /tmp/baseline_$T.csv
done

# 自研 Serving HTTP / SSE 基线
./build/bin/serving_server "$MODEL" --port 18080 --threads 4 --request-timeout-ms 120000
python3 serving/benchmark/serving_http_bench.py \
  --url http://127.0.0.1:18080/v1/completions \
  --tokens 64,128,256 --repeat 5 --warmup 1 --mode both \
  --csv serving/benchmark/data/serving_http_baseline.csv
```

原始数据文件：

- `serving/benchmark/data/serving_backend_baseline.csv`
- `serving/benchmark/data/serving_http_baseline.csv`

## 5. 实验结果

### 5.1 LlamaBackend 直调基线（5 次，均值 / 最小 / 最大）

| 输出 tokens | TTFT (ms) | TPOT (ms) | Tokens/s | Peak RSS (MB) |
|---|---|---|---|---|
| 64 | 108.44 / 101.19 / 116.98 | 42.93 / 41.30 / 44.65 | 22.78 / 21.96 / 23.62 | 943.74 |
| 128 | 115.74 / 104.97 / 128.74 | 43.86 / 42.72 / 44.83 | 22.52 / 21.99 / 23.12 | 943.48 |
| 256 | 150.16 / 126.16 / 184.33 | 50.98 / 47.37 / 55.13 | 19.53 / 18.03 / 20.90 | 943.73 |

### 5.2 自研 Serving HTTP 非流式（5 次，均值 / 最小 / 最大）

| 输出 tokens | E2E (ms) | Tokens/s | 失败/超时 |
|---|---|---|---|
| 64 | 2841.95 / 2754.60 / 3042.78 | 22.55 / 21.03 / 23.23 | 0 |
| 128 | 5588.82 / 5504.84 / 5809.73 | 22.91 / 22.03 / 23.25 | 0 |
| 256 | 13579.25 / 10955.01 / 23320.02 | 20.58 / 10.98 / 23.37 | 0 |

> 说明：非流式 256 tokens 第 1 次出现 23.3s 的明显抖动（其余 4 次约 11.0–11.4s），原始数据保留未剔除；均值受该离群点影响。

### 5.3 自研 Serving SSE 流式（5 次，均值 / 最小 / 最大）

| 输出 tokens | TTFT (ms) | TPOT (ms) | E2E (ms) | Tokens/s | 失败/超时 |
|---|---|---|---|---|---|
| 64 | 124.83 / 109.13 / 143.35 | 49.55 / 42.94 / 56.03 | 3246.83 / 2814.23 / 3673.35 | 19.95 / 17.42 / 22.74 | 0 |
| 128 | 127.36 / 104.74 / 162.88 | 45.29 / 44.29 / 47.01 | 5878.77 / 5745.06 / 6089.84 | 21.78 / 21.02 / 22.28 | 0 |
| 256 | 123.55 / 114.77 / 143.34 | 43.90 / 42.76 / 45.01 | 11316.97 / 11019.94 / 11620.39 | 22.63 / 22.03 / 23.23 | 0 |

## 6. 功能与集成测试证据

```bash
SERVING_TEST_MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf \
  ctest --test-dir build/serving --output-on-failure
```

9/9 通过，其中：

- `serving_real_model_test`：真实 GGUF 模型非流式与 SSE 流式推理；
- `serving_server_test`：非流式、SSE、超时（504 / SSE timeout）、客户端断开取消、503 背压、分帧错误 400、慢客户端高/低水位背压恢复；
- 其余为 UTF-8、Request 生命周期、RequestManager、HTTP Parser、JSON Parser、AsyncEngine、BoundedQueue 单测。

## 7. 已知限制

- Recent Window 真实 KV Cache 集成、压缩开关与压缩 A/B 对比未实现（明确不在本阶段范围）。
- 采样参数虽然会被 JSON Parser 解析和校验，但 `LlamaBackend` 当前固定 greedy sampling。
- 单 Worker 串行执行，不支持并发推理。
- 不支持 Chunked Request Body / HTTP Pipeline / Multipart。
- 客户端半关闭（FIN）按断开处理并取消请求。
- `benchmark/ttft/serving_benchmark.py` 请求的是 llama.cpp 自带 server 的 `/v1/chat/completions:9931`，不是本目录的自研 Serving 实验脚本，不应与本记录混用。
