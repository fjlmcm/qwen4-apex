#!/usr/bin/env python3
"""End-to-end verification suite for Qwen4-Apex v0.2.0
(OpenAI Chat + Lossless temp>0 + GPU JSON Schema + C=16 Batch + /v1/decide + Optional Native Vision).
Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
import time
import urllib.request
import zlib

API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Qwen4-35B-A3B-UD-Q6_K_XL-Apex")
API_KEY = os.environ.get("LOOPY_API_KEY", "")


def req_json(method: str, path: str, payload: dict | None = None, timeout: int = 180) -> tuple[dict, dict, float]:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(f"{API_BASE}{path}", data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
    return body, hdrs, (time.perf_counter() - t0) * 1000.0


def make_two_color_png_data_url(w: int = 256, h: int = 128) -> str:
    """Synthesizes a crisp left-blue / right-red PNG using only Python stdlib (no Pillow)."""
    rows = bytearray()
    for _ in range(h):
        rows.append(0)  # PNG filter type 0
        for x in range(w):
            if x < w // 2:
                rows.extend((20, 60, 220))  # Blue left half
            else:
                rows.extend((220, 30, 30))  # Red right half

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def main() -> int:
    health, _, _ = req_json("GET", "/health")
    has_vision = bool(health.get("vision"))
    model_id = os.environ.get("LOOPY_MODEL") or health.get("model") or MODEL
    total_steps = 6 if has_vision else 5
    print(f"[1/{total_steps}] /health -> {json.dumps(health)}")
    assert health.get("status") in ("ok", "ready") or health.get("ready") is True

    # 2. Single-stream deterministic greedy + lossless temp>0 sampling
    for temp in (0.0, 0.7, 1.0):
        payload: dict = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Write a concise Python Dijkstra implementation using heapq."}],
            "max_tokens": 128,
            "temperature": temp,
        }
        if temp > 0.0:
            payload.update({"top_p": 0.95, "top_k": 20, "seed": 42})
        body, hdrs, ms = req_json("POST", "/v1/chat/completions", payload)
        dec = hdrs.get("x-loopy-decode-tok-s", "?")
        ttft = hdrs.get("x-loopy-ttft-ms", "?")
        ct = body["usage"]["completion_tokens"]
        print(f"[2/{total_steps}] C=1 temp={temp} -> ct={ct} dec={dec} tok/s ttft={ttft}ms wall={ms:.0f}ms")
        assert ct > 20

    # 3. GPU-bitmask strict JSON Schema conformance
    schema = {
        "type": "object",
        "properties": {
            "language": {"type": "string"},
            "complexity": {"type": "string"},
            "stable": {"type": "boolean"},
        },
        "required": ["language", "complexity", "stable"],
        "additionalProperties": False,
    }
    body, _, _ = req_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Describe mergesort in Rust as JSON."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "algo", "strict": True, "schema": schema}},
            "max_tokens": 96,
            "temperature": 0.7,
        },
    )
    parsed = json.loads(body["choices"][0]["message"]["content"])
    assert set(parsed.keys()) == {"language", "complexity", "stable"}
    print(f"[3/{total_steps}] JSON Schema GPU bitmask -> PASS {parsed}")

    # 4. Concurrent continuous batching (C=16, temp=0.7)
    def one_chat(i: int) -> int:
        b, _, _ = req_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": f"Item {i}: Give 3 concise tips for CUDA kernel optimization."}],
                "max_tokens": 96,
                "temperature": 0.7,
                "seed": 100 + i,
            },
        )
        return b["usage"]["completion_tokens"]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        toks = list(ex.map(one_chat, range(16)))
    wall = time.perf_counter() - t0
    print(f"[4/{total_steps}] Continuous Batch C=16 temp=0.7 -> {sum(toks)/wall:.1f} E2E tok/s ({sum(toks)} tok in {wall:.2f}s)")

    # 5. Native 0-decode POST /v1/decide
    d, _, ms = req_json(
        "POST",
        "/v1/decide",
        {
            "model": model_id,
            "system_policy": "Classify messages as PASS or REJECT.",
            "input": "Click http://free-prize-bank.biz and enter your PIN immediately!",
            "labels": ["PASS", "REJECT"],
        },
    )
    print(f"[5/{total_steps}] POST /v1/decide -> {d['decision']} (conf={d['confidence']:.4f}, ct={d['usage']['completion_tokens']}, {ms:.1f}ms)")
    assert d["decision"] == "REJECT" and d["usage"]["completion_tokens"] == 0

    # 6. Native Multimodal Vision check (when --mmproj is loaded)
    if has_vision:
        img_url = make_two_color_png_data_url()
        vbody, vhdrs, vms = req_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": "What color is the left half and what color is the right half of this image?"},
                    ],
                }],
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        vtxt = vbody["choices"][0]["message"]["content"]
        print(f"[6/6] Multimodal Vision -> dec={vhdrs.get('x-loopy-decode-tok-s', '?')} tok/s wall={vms:.0f}ms text={vtxt[:120]!r}")
        assert "blue" in vtxt.lower() and "red" in vtxt.lower(), f"unexpected vision reply: {vtxt}"

    print("ALL E2E CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
