#!/usr/bin/env bash
# Publish local verified multi-arch CUDA binary (bin/loopy-linux-x64.gz) to GitHub Releases.
# Usage: ./scripts/publish_release.sh [v0.1.0]
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-v0.1.0}"
BIN="$DIR/bin/loopy-linux-x64"
GZ="$DIR/bin/loopy-linux-x64.gz"
SUMS="$DIR/bin/SHA256SUMS.txt"

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: GitHub CLI ('gh') is not installed. Install with: brew install gh" >&2
  exit 1
fi

if [[ ! -f "$GZ" ]]; then
  if [[ -f "$BIN" ]]; then
    echo "[release] Compressing $BIN -> $GZ ..."
    gzip -6 -c "$BIN" > "$GZ"
  else
    echo "Error: Missing $GZ (and $BIN). Push tag '$TAG' to trigger GitHub Actions build instead." >&2
    exit 1
  fi
fi

(
  cd "$DIR/bin"
  if [[ -f "loopy-linux-x64" ]]; then
    shasum -a 256 loopy-linux-x64 loopy-linux-x64.gz > SHA256SUMS.txt
  else
    shasum -a 256 loopy-linux-x64.gz > SHA256SUMS.txt
  fi
)

echo "[release] Creating GitHub Release $TAG with multi-arch CUDA binary (sm_80/86/89/90/120a)..."
gh release create "$TAG" "$GZ" "$SUMS" \
  --title "Qwen4-Apex ($TAG) — Multi-Arch CUDA Binary (RTX 5090 / 4090-48G / A800 / H800 / RTX PRO 6000)" \
  --notes "Prebuilt stripped Linux x86_64 CUDA 12.8 binary (GLIBC 2.31+) embedding native SASS across 5 NVIDIA generations: **sm_80 (A100/A800)**, **sm_86 (RTX 3090)**, **sm_89 (RTX 4090 / L40S)**, **sm_90 (H100/H800)**, and **sm_120a (RTX 5090 / RTX PRO 6000 Blackwell)**.

Includes all Qwen4-Apex v0.1.0 breakthroughs: Paged FP8/NF4 QSA KV + 1M context on a single 32GB/48GB/80GB/96GB GPU, native multi-shard split GGUF + zero-VRAM host-pinned \`--ple\` Engram overlay (\`unsloth/UD-Q6_K_XL\` KLD 0.0269 > official FP8) + \`--no-mtp\`, Tensor-Core FP16 Lightning Indexer + 2-pass coarse top-K, Packed Ragged Batch Prefill up to 128 slots, 100% lossless \`temp > 0\` sharpened-topK \$p/q\$ DFlash2 & MTP speculative decoding, and native 0-decode \`POST /v1/decide\`. Automatically fetched and SHA-256 verified by \`./scripts/deploy_local_gpu.sh\`."
