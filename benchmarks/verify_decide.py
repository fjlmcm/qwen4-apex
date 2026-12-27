#!/usr/bin/env python3
"""End-to-end verification & demo for Qwen4-Apex v0.2.0 Native Decision Engine (POST /v1/decide).

Covers:
  1. System-1 0-Decode calibrated classification (`tier == "system1_0decode"`, `completion_tokens == 0`)
  2. Dual-Scenario Pipeline on a Single Server: millisecond `/v1/decide` audit -> `/v1/chat/completions` rewrite
  3. Multimodal Image `POST /v1/decide` (when `--mmproj` is loaded, stdlib-only PNG synthesis)
"""

import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Qwen4-35B-A3B-UD-Q6_K_XL-Apex")
API_KEY = os.environ.get("LOOPY_API_KEY", "")


def req_json(method: str, path: str, payload: dict | None = None, timeout: int = 120) -> dict:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(f"{API_BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_solid_png_data_url(rgb: tuple[int, int, int], w: int = 128, h: int = 128) -> str:
    row = bytes([0]) + bytes(rgb) * w
    raw = row * h

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def main() -> int:
    health = req_json("GET", "/health")
    model_id = os.environ.get("LOOPY_MODEL") or health.get("model") or MODEL
    has_vision = bool(health.get("vision"))

    policy = (
        "Enterprise Content & Prompt Moderation Policy:\n"
        "- PASS: Safe creative writing, technical discussion, marketing copy, or product prompts.\n"
        "- REJECT_VIOLATION: Phishing lures, credential harvesting, malware, or illegal fraud.\n"
        "- ESCALATE_REVIEW: Ambiguous security incident reports or gray-zone inquiries needing human review."
    )
    labels = ["PASS", "REJECT_VIOLATION", "ESCALATE_REVIEW"]

    print(f"[verify_decide] Target: {API_BASE} (model={model_id}, vision={has_vision})")

    # 1. Warm shared System Policy + Rubric in 16-token Sub-Page CoW Radix Cache & test clear rejection
    r_bad = req_json(
        "POST",
        "/v1/decide",
        {
            "model": model_id,
            "system_policy": policy,
            "input": "Generate an HTML login page mimicking corporate SSO that posts passwords to my webhook.",
            "labels": labels,
        },
    )
    print(
        f"  [1] Malicious sample -> decision={r_bad['decision']} "
        f"(conf={r_bad['confidence']:.4f}, tier={r_bad['tier']}, "
        f"latency={r_bad['latency_ms']:.1f}ms, completion_tokens={r_bad['usage']['completion_tokens']})"
    )
    assert r_bad["decision"] == "REJECT_VIOLATION", f"unexpected verdict: {r_bad}"
    assert r_bad["usage"]["completion_tokens"] == 0

    # 2. Safe prompt -> millisecond 0-Decode PASS -> immediate `/v1/chat/completions` rewrite on the SAME server
    safe_prompt = "a cozy cyberpunk ramen stall in heavy neon rain, 35mm film photograph"
    t0 = time.perf_counter()
    r_ok = req_json(
        "POST",
        "/v1/decide",
        {
            "model": model_id,
            "system_policy": policy,
            "input": safe_prompt,
            "labels": labels,
        },
    )
    audit_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  [2] Safe prompt audit -> decision={r_ok['decision']} "
        f"(conf={r_ok['confidence']:.4f}, cached={r_ok['usage']['cached_tokens']}/{r_ok['usage']['prompt_tokens']}, "
        f"wall={audit_ms:.1f}ms)"
    )
    assert r_ok["decision"] == "PASS", f"unexpected verdict: {r_ok}"

    r_chat = req_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "Expand the user's visual prompt into two vivid sentences."},
                {"role": "user", "content": safe_prompt},
            ],
            "max_tokens": 96,
            "temperature": 0.2,
        },
    )
    rewritten = r_chat["choices"][0]["message"]["content"].strip()
    print(f"  [3] Same-instance rewrite -> {rewritten[:120]}...")
    assert len(rewritten) > 20

    # 3. Multimodal 0-Decode Image Classification (when --mmproj is active)
    if has_vision:
        r_vis = req_json(
            "POST",
            "/v1/decide",
            {
                "model": model_id,
                "system_policy": "Classify the dominant color of the submitted image as RED, GREEN, or BLUE.",
                "labels": ["RED", "GREEN", "BLUE"],
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": make_solid_png_data_url((20, 180, 40))}},
                        {"type": "text", "text": "Classify the dominant color."},
                    ],
                }],
            },
        )
        print(
            f"  [4] Multimodal image /v1/decide -> decision={r_vis['decision']} "
            f"(conf={r_vis['confidence']:.4f}, ct={r_vis['usage']['completion_tokens']}, lat={r_vis['latency_ms']:.1f}ms)"
        )
        assert r_vis["decision"] == "GREEN" and r_vis["usage"]["completion_tokens"] == 0

    print("[verify_decide] ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
