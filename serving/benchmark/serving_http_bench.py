#!/usr/bin/env python3
"""HTTP/SSE benchmark client for the custom serving_server.

Uses only the Python standard library. Sends POST /v1/completions requests,
measures TTFT / TPOT / E2E latency / tokens per second, and writes raw CSV rows.
"""

import argparse
import csv
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.parse
from http.client import HTTPConnection

DEFAULT_PROMPT = "Explain how a transformer language model generates text."
CSV_FIELDS = [
    "timestamp",
    "source_commit",
    "dirty",
    "mode",
    "prompt",
    "max_new_tokens",
    "generated_tokens",
    "token_events",
    "output_chars",
    "status",
    "ttft_ms",
    "tpot_ms",
    "e2e_ms",
    "tokens_per_second",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark serving_server /v1/completions")
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/completions")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--tokens", default="64,128,256", help="Comma-separated output token limits")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--mode", choices=["both", "non-stream", "stream"], default="both")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--csv", default="")
    return parser.parse_args()


def git_info():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        commit = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        status = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        ).decode()
        return commit, bool(status.strip())
    except Exception:
        return "unknown", False


def post_request(url, body, timeout):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    conn = HTTPConnection(host, port, timeout=timeout)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Connection": "close",
    }
    conn.request("POST", path, body=payload, headers=headers)
    return conn


def run_non_stream(url, prompt, max_new_tokens, timeout):
    start = time.perf_counter()
    conn = post_request(
        url,
        {"prompt": prompt, "max_new_tokens": max_new_tokens, "stream": False},
        timeout,
    )
    response = conn.getresponse()
    raw = response.read()
    end = time.perf_counter()
    status = response.status
    conn.close()

    result = {
        "mode": "non-stream",
        "generated_tokens": 0,
        "token_events": 0,
        "output_chars": 0,
        "status": status,
        "ttft_ms": "",
        "tpot_ms": "",
        "e2e_ms": (end - start) * 1000.0,
        "tokens_per_second": "",
        "error": "",
    }

    if status != 200:
        result["error"] = raw.decode("utf-8", "replace")[:200]
        return result

    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        result["error"] = "invalid json: %s" % exc
        return result

    text = payload.get("text", "")
    generated = int(payload.get("generated_tokens", 0))
    result["generated_tokens"] = generated
    result["token_events"] = generated
    result["output_chars"] = len(text)
    if result["e2e_ms"] > 0:
        result["tokens_per_second"] = generated * 1000.0 / result["e2e_ms"]
    return result


def run_stream(url, prompt, max_new_tokens, timeout):
    start = time.perf_counter()
    conn = post_request(
        url,
        {"prompt": prompt, "max_new_tokens": max_new_tokens, "stream": True},
        timeout,
    )
    response = conn.getresponse()
    status = response.status

    result = {
        "mode": "stream",
        "generated_tokens": 0,
        "token_events": 0,
        "output_chars": 0,
        "status": status,
        "ttft_ms": "",
        "tpot_ms": "",
        "e2e_ms": "",
        "tokens_per_second": "",
        "error": "",
    }

    if status != 200:
        raw = response.read()
        result["error"] = raw.decode("utf-8", "replace")[:200]
        conn.close()
        return result

    first_token_time = None
    last_token_time = None
    token_events = 0
    output_chars = 0
    generated_tokens = 0
    error = ""

    event_name = None
    while True:
        line = response.readline()
        if not line:
            break
        text = line.decode("utf-8", "replace").rstrip("\r\n")
        if text.startswith("event:"):
            event_name = text[len("event:"):].strip()
            continue
        if not text.startswith("data:"):
            continue
        data_text = text[len("data:"):].strip()
        try:
            data = json.loads(data_text)
        except Exception:
            continue
        if event_name == "token":
            token = data.get("token", "")
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            last_token_time = now
            token_events += 1
            output_chars += len(token)
        elif event_name == "done":
            generated_tokens = int(data.get("generated_tokens", token_events))
        elif event_name == "error":
            error = str(data.get("error", ""))
        event_name = None

    end = time.perf_counter()
    conn.close()

    result["generated_tokens"] = generated_tokens or token_events
    result["token_events"] = token_events
    result["output_chars"] = output_chars
    result["e2e_ms"] = (end - start) * 1000.0
    result["error"] = error

    if first_token_time is not None:
        result["ttft_ms"] = (first_token_time - start) * 1000.0
    if first_token_time is not None and last_token_time is not None and token_events > 1:
        result["tpot_ms"] = (last_token_time - first_token_time) * 1000.0 / (token_events - 1)
    if result["e2e_ms"] > 0 and result["generated_tokens"] > 0:
        result["tokens_per_second"] = result["generated_tokens"] * 1000.0 / result["e2e_ms"]
    return result


def main():
    args = parse_args()
    tokens_list = [int(x) for x in args.tokens.split(",") if x.strip()]
    modes = ["non-stream", "stream"] if args.mode == "both" else [args.mode]
    source_commit, dirty = git_info()

    rows = []
    total_requests = 0

    for mode in modes:
        runner = run_non_stream if mode == "non-stream" else run_stream
        for max_tokens in tokens_list:
            for _ in range(args.warmup):
                total_requests += 1
                try:
                    runner(args.url, args.prompt, max_tokens, args.timeout)
                except Exception as exc:
                    print("warmup error (%s, %d): %s" % (mode, max_tokens, exc), file=sys.stderr)

            for run in range(1, args.repeat + 1):
                total_requests += 1
                timestamp = datetime.datetime.now().isoformat(timespec="seconds")
                try:
                    res = runner(args.url, args.prompt, max_tokens, args.timeout)
                except Exception as exc:
                    res = {
                        "mode": mode,
                        "generated_tokens": 0,
                        "token_events": 0,
                        "output_chars": 0,
                        "status": 0,
                        "ttft_ms": "",
                        "tpot_ms": "",
                        "e2e_ms": "",
                        "tokens_per_second": "",
                        "error": str(exc),
                    }

                row = {
                    "timestamp": timestamp,
                    "source_commit": source_commit,
                    "dirty": str(dirty).lower(),
                    "mode": mode,
                    "prompt": args.prompt,
                    "max_new_tokens": max_tokens,
                    "generated_tokens": res["generated_tokens"],
                    "token_events": res["token_events"],
                    "output_chars": res["output_chars"],
                    "status": res["status"],
                    "ttft_ms": ("%.4f" % res["ttft_ms"]) if isinstance(res["ttft_ms"], (int, float)) else "",
                    "tpot_ms": ("%.4f" % res["tpot_ms"]) if isinstance(res["tpot_ms"], (int, float)) else "",
                    "e2e_ms": ("%.4f" % res["e2e_ms"]) if isinstance(res["e2e_ms"], (int, float)) else "",
                    "tokens_per_second": ("%.4f" % res["tokens_per_second"])
                    if isinstance(res["tokens_per_second"], (int, float))
                    else "",
                    "error": res["error"],
                }
                rows.append(row)
                print(
                    "[%s] max_tokens=%d run=%d/%d status=%s generated=%s ttft=%s tpot=%s e2e=%s tok/s=%s"
                    % (
                        mode,
                        max_tokens,
                        run,
                        args.repeat,
                        row["status"],
                        row["generated_tokens"],
                        row["ttft_ms"] or "-",
                        row["tpot_ms"] or "-",
                        row["e2e_ms"] or "-",
                        row["tokens_per_second"] or "-",
                    )
                )

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print("CSV saved to %s" % args.csv)

    # 汇总输出（按 mode + max_new_tokens）
    print("\n=== Summary ===")
    groups = {}
    for row in rows:
        if row["status"] != 200:
            continue
        key = (row["mode"], row["max_new_tokens"])
        groups.setdefault(key, []).append(row)

    for key in sorted(groups):
        group = groups[key]
        e2e = [float(r["e2e_ms"]) for r in group if r["e2e_ms"]]
        tps = [float(r["tokens_per_second"]) for r in group if r["tokens_per_second"]]
        ttft = [float(r["ttft_ms"]) for r in group if r["ttft_ms"]]
        tpot = [float(r["tpot_ms"]) for r in group if r["tpot_ms"]]

        def fmt(values):
            if not values:
                return "-"
            return "mean=%.2f min=%.2f max=%.2f" % (
                statistics.mean(values),
                min(values),
                max(values),
            )

        print(
            "%s tokens=%s n=%d e2e[ms](%s) ttft[ms](%s) tpot[ms](%s) tok/s(%s)"
            % (
                key[0],
                key[1],
                len(group),
                fmt(e2e),
                fmt(ttft),
                fmt(tpot),
                fmt(tps),
            )
        )
    print("total requests: %d" % total_requests)


if __name__ == "__main__":
    main()
