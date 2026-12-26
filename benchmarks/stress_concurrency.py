#!/usr/bin/env python3
"""High-Concurrency Stress Test Suite for Qwen4-Apex (C = 1 -> 128 Continuous Batching)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
import urllib.request

API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Qwen4-35B-A3B-UD-Q6_K_XL-Apex")
API_KEY = os.environ.get("LOOPY_API_KEY", "")

PROMPTS = [
    "Implement Dijkstra's shortest path in Python with heapq and type annotations.",
    "Explain CUDA warp shuffle reductions with a short C++ kernel example.",
    "Implement an O(1) LRU cache in Rust with brief comments.",
    "Compare FP8 and NF4 paged KV cache quantization in 5 concise bullet points.",
]


def one_req(i: int, temp: float, max_tokens: int) -> tuple[int, float, float]:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    payload: dict = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
    }
    if temp > 0.0:
        payload.update({"top_p": 0.95, "top_k": 20, "seed": 42 + i})
    req = urllib.request.Request(
        f"{API_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
    ct = body["usage"]["completion_tokens"]
    ttft = float(hdrs.get("x-loopy-ttft-ms", 0.0) or 0.0)
    dec = float(hdrs.get("x-loopy-decode-tok-s", 0.0) or 0.0)
    return ct, ttft, dec


def sweep(conc: int, temp: float = 0.7, max_tokens: int = 128) -> None:
    _ = one_req(0, temp, 32)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        rows = list(ex.map(lambda i: one_req(i, temp, max_tokens), range(conc)))
    wall = time.perf_counter() - t0
    tot_ct = sum(r[0] for r in rows)
    avg_ttft = sum(r[1] for r in rows) / len(rows)
    agg_dec = sum(r[2] for r in rows)
    print(f"C={conc:3d} temp={temp:.1f} | agg_e2e={tot_ct/wall:7.1f} tok/s | agg_dec={agg_dec:7.1f} tok/s | avg_ttft={avg_ttft:6.1f} ms | wall={wall:.2f}s")


if __name__ == "__main__":
    levels = [int(x) for x in sys.argv[1:]] or [1, 16, 32, 64]
    for c in levels:
        sweep(c, temp=0.0)
        sweep(c, temp=0.7)
