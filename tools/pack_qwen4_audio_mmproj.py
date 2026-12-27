#!/usr/bin/env python3
"""Pack Qwen3-Omni AuT Audio Encoder (648M, shard 1 only) + Qwen4-Omni Zero-LoRA Projector (17.3M)
into a single self-contained GGUF v3 file (`qwen4-audio-aut-bf16.gguf`, ~1.33 GiB) for `loopy serve --audioproj`.

Zero runtime Python dependency: loopy loads this single GGUF natively in Rust/CUDA (`qwen4_audio.cu`),
quantizing the 32-layer Transformer to FP8 E4M3 on sm_89/90/120a (~0.68 GiB VRAM) or BF16 on sm_80/86 (~1.33 GiB VRAM).

Usage:
    python3 tools/pack_qwen4_audio_mmproj.py \
        --aut-safetensors /path/to/model-00001-of-00015.safetensors \
        --projector-pt /path/to/cp1_aut_qwen4_projector.pt \
        --out qwen4-audio-aut-bf16.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import numpy as np
import torch

try:
    from safetensors import safe_open as _st_safe_open
except ImportError:
    _st_safe_open = None


def load_aut_tensors_from_safetensors(path: str) -> dict[str, torch.Tensor]:
    aut: dict[str, torch.Tensor] = {}
    if _st_safe_open is not None:
        with _st_safe_open(path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("thinker.audio_tower."):
                    aut[k[len("thinker.audio_tower."):]] = sf.get_tensor(k)
                elif k.startswith(("conv2d", "conv_out", "layers.", "ln_post", "proj1", "proj2")):
                    aut[k] = sf.get_tensor(k)
        return aut

    # Zero-dependency fallback reader for safetensors v1 (BF16 / F16 / F32)
    dtype_map = {
        "F32": (torch.float32, 4),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
    }
    with open(path, "rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            if k.startswith("thinker.audio_tower."):
                short = k[len("thinker.audio_tower."):]
            elif k.startswith(("conv2d", "conv_out", "layers.", "ln_post", "proj1", "proj2")):
                short = k
            else:
                continue
            dt, _ = dtype_map[meta["dtype"]]
            lo, hi = meta["data_offsets"]
            fp.seek(data_base + lo)
            raw = bytearray(fp.read(hi - lo))
            t = torch.frombuffer(raw, dtype=dt).reshape(tuple(meta["shape"])).clone()
            aut[short] = t
    return aut

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30


def write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def write_kv_str(buf: bytearray, k: str, v: str) -> None:
    write_str(buf, k)
    buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
    write_str(buf, v)


def write_kv_u32(buf: bytearray, k: str, v: int) -> None:
    write_str(buf, k)
    buf.extend(struct.pack("<II", GGUF_TYPE_UINT32, int(v)))


def write_kv_f32(buf: bytearray, k: str, v: float) -> None:
    write_str(buf, k)
    buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, float(v)))


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    t_bf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return t_bf.view(torch.int16).numpy().tobytes()


def tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    t_f32 = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return t_f32.numpy().tobytes()


def align_up(n: int, a: int = GGUF_ALIGNMENT) -> int:
    return (n + a - 1) & ~(a - 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aut-safetensors", required=True, help="Qwen3-Omni shard 1 safetensors (or extracted aut_encoder.safetensors)")
    ap.add_argument("--projector-pt", required=True, help="leezhuuu/Qwen4-Omni-35B-A3B-Bridge cp1_aut_qwen4_projector.pt")
    ap.add_argument("--out", required=True, help="Output GGUF path (e.g. qwen4-audio-aut-bf16.gguf)")
    args = ap.parse_args()

    # Load AuT weights (supports either thinker.audio_tower.* prefix or bare prefix)
    aut = load_aut_tensors_from_safetensors(args.aut_safetensors)
    assert len(aut) >= 500, f"Expected >= 500 AuT tensors, found {len(aut)}"

    ck = torch.load(args.projector_pt, map_location="cpu", weights_only=False)
    proj_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    # Infer dims
    d_model = int(aut["ln_post.weight"].shape[0])       # 1280
    n_layers = sum(1 for k in aut if k.endswith(".self_attn.out_proj.weight"))  # 32
    ffn_dim = int(aut["layers.0.fc1.weight"].shape[0])  # 5120
    ds_h = int(aut["conv2d1.weight"].shape[0])          # 480
    out_dim = int(aut["proj2.weight"].shape[0])         # 2048
    proj_hid = int(proj_sd["fc1.weight"].shape[0])      # 4096
    llm_dim = int(proj_sd["fc2.weight"].shape[0])       # 2048
    res_alpha = float(proj_sd["res_alpha"].float().item())
    log_scale = float(proj_sd["log_scale"].float().item())
    eff_scale = float(np.exp(np.clip(log_scale, -5.0, 2.0)))

    print(
        f"[pack-audio] AuT: layers={n_layers} d={d_model} ffn={ffn_dim} conv_h={ds_h} out={out_dim} | "
        f"Projector: {out_dim}->{proj_hid}->{llm_dim} res_alpha={res_alpha:.4f} rms_scale={eff_scale:.4f}",
        flush=True,
    )

    # Build ordered tensor list: (name, ggml_type, gguf_dims_ne0_first, raw_bytes)
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_f32(name: str, t: torch.Tensor) -> None:
        # GGUF dims are reversed relative to PyTorch row-major shape (ne0 = innermost dim).
        dims = tuple(reversed(t.shape)) if t.ndim > 0 else (1,)
        tensors.append((name, GGML_TYPE_F32, dims, tensor_to_f32_bytes(t)))

    def add_bf16(name: str, t: torch.Tensor) -> None:
        dims = tuple(reversed(t.shape))
        tensors.append((name, GGML_TYPE_BF16, dims, tensor_to_bf16_bytes(t)))

    # 1. Conv2D frontend (keep F32 for conv2d1/2/3 — only ~4M params = 16 MB, exact accuracy!)
    for idx in (1, 2, 3):
        add_f32(f"a.conv2d.{idx}.weight", aut[f"conv2d{idx}.weight"])
        add_f32(f"a.conv2d.{idx}.bias", aut[f"conv2d{idx}.bias"])
    add_bf16("a.conv_out.weight", aut["conv_out.weight"])  # [1280, 7680]

    # 2. 32 Transformer encoder layers (merge Q, K, V into single [3*d_model, d_model] for 1 TC GEMM!)
    for il in range(n_layers):
        p = f"layers.{il}"
        add_f32(f"a.blk.{il}.ln1.weight", aut[f"{p}.self_attn_layer_norm.weight"])
        add_f32(f"a.blk.{il}.ln1.bias", aut[f"{p}.self_attn_layer_norm.bias"])
        qkv_w = torch.cat([
            aut[f"{p}.self_attn.q_proj.weight"],
            aut[f"{p}.self_attn.k_proj.weight"],
            aut[f"{p}.self_attn.v_proj.weight"],
        ], dim=0)
        qkv_b = torch.cat([
            aut[f"{p}.self_attn.q_proj.bias"],
            aut[f"{p}.self_attn.k_proj.bias"],
            aut[f"{p}.self_attn.v_proj.bias"],
        ], dim=0)
        add_bf16(f"a.blk.{il}.qkv.weight", qkv_w)
        add_f32(f"a.blk.{il}.qkv.bias", qkv_b)
        add_bf16(f"a.blk.{il}.out.weight", aut[f"{p}.self_attn.out_proj.weight"])
        add_f32(f"a.blk.{il}.out.bias", aut[f"{p}.self_attn.out_proj.bias"])
        add_f32(f"a.blk.{il}.ln2.weight", aut[f"{p}.final_layer_norm.weight"])
        add_f32(f"a.blk.{il}.ln2.bias", aut[f"{p}.final_layer_norm.bias"])
        add_bf16(f"a.blk.{il}.fc1.weight", aut[f"{p}.fc1.weight"])
        add_f32(f"a.blk.{il}.fc1.bias", aut[f"{p}.fc1.bias"])
        add_bf16(f"a.blk.{il}.fc2.weight", aut[f"{p}.fc2.weight"])
        add_f32(f"a.blk.{il}.fc2.bias", aut[f"{p}.fc2.bias"])

    # 3. AuT post head
    add_f32("a.ln_post.weight", aut["ln_post.weight"])
    add_f32("a.ln_post.bias", aut["ln_post.bias"])
    add_bf16("a.proj1.weight", aut["proj1.weight"])
    add_f32("a.proj1.bias", aut["proj1.bias"])
    add_bf16("a.proj2.weight", aut["proj2.weight"])
    add_f32("a.proj2.bias", aut["proj2.bias"])

    # 4. AuTToQwen4Projector (Zero-LoRA RMS-matched residual MLP bridge)
    add_f32("p.in_norm.weight", proj_sd["in_norm.weight"])
    add_bf16("p.fc1.weight", proj_sd["fc1.weight"])
    add_f32("p.fc1.bias", proj_sd["fc1.bias"])
    add_bf16("p.fc2.weight", proj_sd["fc2.weight"])
    add_f32("p.fc2.bias", proj_sd["fc2.bias"])
    add_f32("p.out_norm.weight", proj_sd["out_norm.weight"])

    # Serialize GGUF v3 header + KV + tensor descriptors + aligned payload
    kv = bytearray()
    kvs = [
        ("general.architecture", "str", "qwen4-audio"),
        ("general.name", "str", "Qwen4-Omni-AuT-Bridge-ZeroLoRA"),
        ("audio.d_model", "u32", d_model),
        ("audio.n_layers", "u32", n_layers),
        ("audio.n_heads", "u32", d_model // 64),
        ("audio.head_dim", "u32", 64),
        ("audio.ffn_dim", "u32", ffn_dim),
        ("audio.downsample_hidden", "u32", ds_h),
        ("audio.num_mel_bins", "u32", 128),
        ("audio.n_window", "u32", 50),
        ("audio.n_window_infer", "u32", 800),
        ("audio.output_dim", "u32", out_dim),
        ("audio.proj_hidden", "u32", proj_hid),
        ("audio.llm_dim", "u32", llm_dim),
        ("audio.proj_res_alpha", "f32", res_alpha),
        ("audio.proj_rms_scale", "f32", eff_scale),
        ("general.alignment", "u32", GGUF_ALIGNMENT),
    ]
    for k, kind, v in kvs:
        if kind == "str":
            write_kv_str(kv, k, v)
        elif kind == "u32":
            write_kv_u32(kv, k, v)
        else:
            write_kv_f32(kv, k, v)

    t_meta = bytearray()
    cur_off = 0
    offsets = []
    for name, gtype, dims, raw in tensors:
        write_str(t_meta, name)
        t_meta.extend(struct.pack("<I", len(dims)))
        for d in dims:
            t_meta.extend(struct.pack("<Q", d))
        t_meta.extend(struct.pack("<IQ", gtype, cur_off))
        offsets.append(cur_off)
        cur_off = align_up(cur_off + len(raw), GGUF_ALIGNMENT)

    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    hdr.extend(kv)
    hdr.extend(t_meta)
    pad_hdr = align_up(len(hdr), GGUF_ALIGNMENT) - len(hdr)
    hdr.extend(b"\x00" * pad_hdr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fp:
        fp.write(hdr)
        written = 0
        for (name, _, _, raw), off in zip(tensors, offsets):
            if off > written:
                fp.write(b"\x00" * (off - written))
                written = off
            fp.write(raw)
            written += len(raw)
        if cur_off > written:
            fp.write(b"\x00" * (cur_off - written))
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[pack-audio] Wrote {args.out} ({len(tensors)} tensors, {sz_mb:.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
