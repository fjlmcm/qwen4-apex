#!/usr/bin/env bash
# Qwen4-Apex v0.3.0 · Bare-Metal Linux NVIDIA GPU One-Command Launcher
# Supports:
#   - 24 GB GPUs (RTX 4090 24G sm_89)                        -> NVFP4 (20.25 GiB) + --no-mtp + DFlash2 (527 tok/s, <1 GiB RSS w/ --engram-stream)
#   - 2x 24 GB GPUs (2x RTX 4090 --tp 2 --no-mtp)            -> Unsloth UD-Q6_K_XL + DFlash2 + FP8 ViT + C=16 (765 tok/s)
#   - 32 GB GPUs (RTX 5090 sm_120a)                          -> NVFP4 (750 tok/s, 10.97K mxf4nvf4 prefill) / Q4_K_M + DFlash2 + Vision/Video (1M NF4)
#                                                               OR QUALITY=ud-q6 -> Unsloth UD-Q6_K_XL (--no-mtp --kv-bits 4 + engram-Q8_0, 0 VRAM PLE!)
#   - 48 GB GPUs (RTX 4090 48G / L40S / RTX 6000 Ada sm_89)  -> Unsloth UD-Q6_K_XL + engram-Q8_0 + Vision/Video/Audio Omni + 1M FP8!
#   - 80 GB GPUs (A100 / A800 sm_80, H100 / H800 sm_90)      -> Unsloth UD-Q6_K_XL / Q4_K_M + FP16 TC DFlash2 + C=128 + 1M FP8!
#   - 96 GB GPUs (RTX PRO 6000 Blackwell sm_120a)            -> Unsloth UD-Q6_K_XL + engram-Q8_0 + Vision/Video + 5.45M FP8 / 10.04M NF4 KV!
#
# Environment toggles:
#   QUALITY=auto|ud-q6|q4     (default: auto -> ud-q6 on >=46GB, q4 on 32GB; set QUALITY=ud-q6 on 32GB for --no-mtp near-lossless)
#   ENABLE_VISION=auto|1|0    (default: auto -> downloads & attaches 861 MiB mmproj-BF16.gguf on >=32GB except 32GB ud-q6)
#   ENABLE_DFLASH=1|0         (default: 1 -> downloads & attaches RadixArk/Qwen4-35B-A3B-Dflash2 790MB drafter)
#   DECISION_MODE=0|1         (default: 0 -> set 1 for dedicated 0-decode POST /v1/decide Mega-Pool)
#   KV_BITS=4|8|16            (default: auto -> 4 for 32GB 1M or 32GB ud-q6, 8 FP8 everywhere else)
#   MEGA_KV_POOL=0|1          (default: 1 on >=46GB or DECISION_MODE=1)
#   GDN_BF16=1|0              (default: 1 -> BF16 GDN recurrent state for high concurrency)
#   HF_ENDPOINT=https://huggingface.co  (set https://hf-mirror.com in China if needed)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_PATH="${LOOPY_BIN:-$ROOT/bin/loopy-linux-x64}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
QUALITY="${QUALITY:-auto}"
ENABLE_VISION="${ENABLE_VISION:-auto}"
ENABLE_DFLASH="${ENABLE_DFLASH:-1}"
DECISION_MODE="${DECISION_MODE:-0}"
KV_BITS="${KV_BITS:-}"
CTX_SIZE="${CTX_SIZE:-}"
MEGA_KV_POOL="${MEGA_KV_POOL:-}"
GDN_BF16="${GDN_BF16:-1}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_ENDPOINT="${HF_ENDPOINT%/}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[qwen4-apex] Error: nvidia-smi not found. An NVIDIA GPU (Ampere sm_80+) with >= 32 GB VRAM is required." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' \r\n')"
CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"

if [[ "$CC_RAW" -lt 80 ]]; then
  echo "[qwen4-apex] Error: GPU '$GPU_NAME' (sm_$CC_RAW) is older than Ampere sm_80." >&2
  exit 1
fi
if (( VRAM_MIB < 30000 )); then
  echo "[qwen4-apex] Warning: Detected ${VRAM_MIB} MiB VRAM (< 30 GB). Qwen4-35B-A3B Q4_K_M requires ~22 GiB trunk VRAM + KV; proceeding with NF4 KV & --no-mtp." >&2
fi

if [[ "$QUALITY" == "auto" ]]; then
  if (( VRAM_MIB >= 46000 )); then
    QUALITY="ud-q6"
  else
    QUALITY="q4"
  fi
fi

NO_MTP=0
if [[ "$QUALITY" == "ud-q6" ]] && (( VRAM_MIB < 40000 )); then
  NO_MTP=1
fi
if (( VRAM_MIB < 30000 )); then
  NO_MTP=1
fi

if [[ -n "${QWEN4_PARALLEL:-}" ]]; then
  PARALLEL="$QWEN4_PARALLEL"
elif (( VRAM_MIB >= 75000 )); then
  PARALLEL=128
elif (( VRAM_MIB >= 46000 )); then
  PARALLEL=64
elif [[ "$QUALITY" == "ud-q6" ]]; then
  PARALLEL=1
elif (( VRAM_MIB >= 30000 )); then
  PARALLEL=64
else
  PARALLEL=8
fi

if [[ -z "$KV_BITS" ]]; then
  if [[ "$NO_MTP" == "1" ]]; then
    KV_BITS=4
  else
    KV_BITS=8
  fi
fi

if [[ -z "$CTX_SIZE" ]]; then
  if [[ "$DECISION_MODE" == "1" ]]; then
    CTX_SIZE=4096
  elif [[ "$QUALITY" == "ud-q6" ]] && (( VRAM_MIB < 40000 )); then
    CTX_SIZE=131072
  elif (( VRAM_MIB >= 46000 )); then
    CTX_SIZE=1048576
  else
    CTX_SIZE=262144
  fi
fi

if [[ -z "$MEGA_KV_POOL" ]]; then
  if [[ "$DECISION_MODE" == "1" ]] || (( VRAM_MIB >= 46000 )); then
    MEGA_KV_POOL=1
  else
    MEGA_KV_POOL=0
  fi
fi

if [[ "$ENABLE_VISION" == "auto" ]]; then
  if [[ "$QUALITY" == "ud-q6" ]] && (( VRAM_MIB < 40000 )); then
    ENABLE_VISION=0
  elif (( VRAM_MIB >= 30000 )); then
    ENABLE_VISION=1
  else
    ENABLE_VISION=0
  fi
fi

if [[ "$DECISION_MODE" == "1" ]]; then
  ENABLE_DFLASH=0
  MEGA_KV_POOL=1
  echo "[qwen4-apex] DECISION_MODE=1 enabled: Dedicated 0-decode POST /v1/decide Mega-Pool (--mega-pool --spec off)"
fi

echo "[qwen4-apex] GPU: $GPU_NAME (${VRAM_MIB} MiB, sm_${CC_RAW}) | QUALITY=$QUALITY | NO_MTP=$NO_MTP | VISION=$ENABLE_VISION | DFLASH2=$ENABLE_DFLASH | CTX=$CTX_SIZE | PARALLEL=$PARALLEL | KV_BITS=$KV_BITS | MEGA_POOL=$MEGA_KV_POOL | GDN_BF16=$GDN_BF16"

resolve_release_base() {
  if [[ -n "${LOOPY_RELEASE_URL:-}" ]]; then
    echo "$LOOPY_RELEASE_URL"
    return 0
  fi
  local origin slug
  origin="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
  if [[ "$origin" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
    slug="${BASH_REMATCH[1]}"
    echo "https://github.com/${slug}/releases/latest/download"
    return 0
  fi
  echo "https://github.com/fjlmcm/qwen4-apex/releases/latest/download"
}

if [[ ! -x "$BIN_PATH" ]]; then
  mkdir -p "$(dirname "$BIN_PATH")"
  REL_BASE="$(resolve_release_base)"
  if [[ -f "${BIN_PATH}.gz" ]]; then
    echo "[qwen4-apex] Extracting local ${BIN_PATH}.gz ..."
    gunzip -c "${BIN_PATH}.gz" > "$BIN_PATH"
    chmod +x "$BIN_PATH"
  elif curl -fsSL --retry 3 -o "${BIN_PATH}.gz.tmp" "${REL_BASE}/loopy-linux-x64.gz" 2>/dev/null; then
    if curl -fsSL --retry 3 -o "${BIN_PATH}.sha256.tmp" "${REL_BASE}/SHA256SUMS.txt" 2>/dev/null; then
      EXPECTED_SHA="$(awk '/loopy-linux-x64\.gz$/{print $1}' "${BIN_PATH}.sha256.tmp" | head -n1)"
      ACTUAL_SHA="$(sha256sum "${BIN_PATH}.gz.tmp" | awk '{print $1}')"
      if [[ -n "$EXPECTED_SHA" ]] && [[ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]]; then
        echo "[qwen4-apex] Error: SHA-256 mismatch on downloaded binary ($ACTUAL_SHA != $EXPECTED_SHA)" >&2
        rm -f "${BIN_PATH}.gz.tmp" "${BIN_PATH}.sha256.tmp"
        exit 1
      fi
      rm -f "${BIN_PATH}.sha256.tmp"
    fi
    gunzip -c "${BIN_PATH}.gz.tmp" > "${BIN_PATH}.tmp"
    rm -f "${BIN_PATH}.gz.tmp"
    mv "${BIN_PATH}.tmp" "$BIN_PATH"
    chmod +x "$BIN_PATH"
    echo "[qwen4-apex] Downloaded & verified prebuilt multi-arch CUDA binary from ${REL_BASE}"
  else
    rm -f "${BIN_PATH}.gz.tmp" "${BIN_PATH}.sha256.tmp" "${BIN_PATH}.tmp"
    echo "[qwen4-apex] Building native CUDA binary from source for sm_${CC_RAW}..."
    ARCH="$CC_RAW"
    [[ "$ARCH" == "120" ]] && ARCH="120a"
    if ! command -v cargo >/dev/null 2>&1; then
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
      export PATH="$HOME/.cargo/bin:$PATH"
    fi
    (
      cd "$ROOT"
      LOOPY_CUDA_ARCHS="$ARCH" cargo build --release --locked -p loopy-cli --bin loopy
      strip target/release/loopy
      cp target/release/loopy "$BIN_PATH"
      chmod +x "$BIN_PATH"
    )
  fi
fi

mkdir -p "$MODEL_DIR"
AUTH_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

dl() {
  local out="$MODEL_DIR/$1" url="$2"
  mkdir -p "$(dirname "$out")"
  if [[ ! -s "$out" ]]; then
    echo "[dl] Downloading $1 ..."
    curl -fSL --retry 4 --retry-delay 2 -C - "${AUTH_ARGS[@]}" -o "${out}.part" "$url"
    mv "${out}.part" "$out"
    echo "[dl] Completed $1"
  fi
}

PLE_GGUF=""
if [[ "$QUALITY" == "ud-q6" ]]; then
  MAIN_GGUF="Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
  MAIN_URL="${HF_ENDPOINT}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
  PLE_GGUF="Qwen4-35B-A3B-engram-Q8_0.gguf_file"
  PLE_URL="${HF_ENDPOINT}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
  MODEL_ALIAS="Qwen4-35B-A3B-UD-Q6_K_XL-Apex"
else
  MAIN_GGUF="Qwen4-35B-A3B-Q4_K_M.gguf"
  MAIN_URL="${HF_ENDPOINT}/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf"
  MODEL_ALIAS="Qwen4-35B-A3B-Q4_K_M-Apex"
fi

dl "$MAIN_GGUF" "$MAIN_URL" &
PID_M=$!
PID_P=""
if [[ -n "$PLE_GGUF" ]]; then
  dl "$PLE_GGUF" "$PLE_URL" &
  PID_P=$!
fi
PID_V=""
if [[ "$ENABLE_VISION" == "1" ]]; then
  dl "mmproj-BF16.gguf" "${HF_ENDPOINT}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf" &
  PID_V=$!
fi
PID_D1=""
PID_D2=""
if [[ "$ENABLE_DFLASH" == "1" ]]; then
  dl "dflash2/config.json" "${HF_ENDPOINT}/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json" &
  PID_D1=$!
  dl "dflash2/model.safetensors" "${HF_ENDPOINT}/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors" &
  PID_D2=$!
fi

wait "$PID_M"
[[ -n "$PID_P" ]] && wait "$PID_P"
[[ -n "$PID_V" ]] && wait "$PID_V"
[[ -n "$PID_D1" ]] && wait "$PID_D1"
[[ -n "$PID_D2" ]] && wait "$PID_D2"

EXTRA_ARGS=()
if [[ -n "$PLE_GGUF" ]]; then
  EXTRA_ARGS+=(--ple "$MODEL_DIR/$PLE_GGUF")
fi
if [[ "$ENABLE_VISION" == "1" ]]; then
  EXTRA_ARGS+=(--mmproj "$MODEL_DIR/mmproj-BF16.gguf")
else
  export LOOPY_QWEN4_MMPROJ=off
fi
if [[ "$NO_MTP" == "1" ]]; then
  EXTRA_ARGS+=(--no-mtp)
fi
if [[ "$DECISION_MODE" == "1" ]]; then
  EXTRA_ARGS+=(--spec off --mega-pool)
else
  if [[ "$ENABLE_DFLASH" == "1" ]]; then
    EXTRA_ARGS+=(--assistant "$MODEL_DIR/dflash2" --spec auto)
  else
    EXTRA_ARGS+=(--spec auto)
  fi
  if [[ "$MEGA_KV_POOL" == "1" ]]; then
    EXTRA_ARGS+=(--mega-pool)
  fi
fi

export LOOPY_QWEN4_GDN_BF16="$GDN_BF16"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/local/cuda-12/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
echo "[qwen4-apex] Starting OpenAI Chat + Anthropic Messages + JSON Schema + Native /v1/decide API & Web UI on http://${HOST}:${PORT} ..."
exec "$BIN_PATH" serve "$MODEL_DIR/$MAIN_GGUF" \
  "${EXTRA_ARGS[@]}" \
  --model-alias "$MODEL_ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  --ctx-size "$CTX_SIZE" \
  --kv-bits "$KV_BITS" \
  --parallel "$PARALLEL" \
  --max-tokens 8192
