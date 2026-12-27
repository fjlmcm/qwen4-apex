# syntax=docker/dockerfile:1

ARG CUDA_VERSION=12.8.2
ARG UBUNTU_VERSION=24.04
# BUILD_MODE:
#   - "source"   (default): compile CUDA + Rust from local source (sm_80,86,89,90,120a)
#   - "prebuilt": fetch & SHA-256 verify the official GitHub Release binary (~10s build)
ARG BUILD_MODE=source

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS source-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

ARG LOOPY_CUDA_ARCHS=80,86,89,90,120a
ENV LOOPY_CUDA_ARCHS=${LOOPY_CUDA_ARCHS}

WORKDIR /src
COPY . .
RUN cargo build --release --locked -p loopy-cli --bin loopy \
 && strip target/release/loopy \
 && install -Dm755 target/release/loopy /out/loopy

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS prebuilt-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gzip \
 && rm -rf /var/lib/apt/lists/*

ARG PREBUILT_TAG=latest
WORKDIR /tmp/fetch
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN set -euo pipefail; \
    if [ "${PREBUILT_TAG}" = "latest" ]; then \
      BASE_URL="https://github.com/fjlmcm/qwen4-apex/releases/latest/download"; \
    else \
      BASE_URL="https://github.com/fjlmcm/qwen4-apex/releases/download/${PREBUILT_TAG}"; \
    fi; \
    curl -fsSL -H "Cache-Control: no-cache" --retry 4 -o loopy-linux-x64.gz "${BASE_URL}/loopy-linux-x64.gz"; \
    curl -fsSL -H "Cache-Control: no-cache" --retry 4 -o SHA256SUMS.txt "${BASE_URL}/SHA256SUMS.txt"; \
    grep -E "[[:space:]]loopy-linux-x64\.gz$" SHA256SUMS.txt | sha256sum -c -; \
    gzip -dc loopy-linux-x64.gz > loopy-linux-x64; \
    grep -E "[[:space:]]loopy-linux-x64$" SHA256SUMS.txt | sha256sum -c -; \
    install -Dm755 loopy-linux-x64 /out/loopy

FROM ${BUILD_MODE}-builder AS selected-builder

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

LABEL org.opencontainers.image.title="qwen4-apex" \
      org.opencontainers.image.description="Native CUDA + Rust multimodal inference & decision engine for Qwen4-35B-A3B (27-layer BF16 ViT Vision & Video + 3D Interleaved M-RoPE, 1M context, split GGUF + zero-VRAM --ple Engram, lossless temp>0 DFlash2/MTP, 128-slot packed batching, multimodal 0-decode /v1/decide) across 32GB-96GB GPUs (sm_80/86/89/90/120a)" \
      org.opencontainers.image.source="https://github.com/fjlmcm/qwen4-apex" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash loopy \
 && mkdir -p /models \
 && chown -R loopy:loopy /models

COPY --from=selected-builder /out/loopy /usr/local/bin/loopy
COPY --chmod=0755 scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENV HOME=/home/loopy \
    LOOPY_MODELS_DIR=/models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

VOLUME ["/models"]
USER loopy
WORKDIR /home/loopy

EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${LOOPY_PORT:-8000}/ready || curl -fsS http://127.0.0.1:8080/ready || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
# Default command serves Qwen4-35B-A3B at 262,144 context with FP8 KV on port 8000.
# - 32 GB GPU (RTX 5090):
#     LOOPY_PULL_MODELS="qwen4-35b,qwen4-35b-mmproj"
# - 48 GB–96 GB GPU (4090-48G / A800 / H800 / PRO 6000):
#     LOOPY_PULL_MODELS="qwen4-35b-ud-q6_k_xl,qwen4-35b-engram-q8_0,qwen4-35b-mmproj"
#     LOOPY_MODEL="qwen4-35b-ud-q6_k_xl" LOOPY_QWEN4_PLE="/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
#   (`mmproj-BF16.gguf` in /models is auto-discovered, or override via LOOPY_QWEN4_MMPROJ / --mmproj)
CMD ["serve", "qwen4-35b", "--ctx-size", "262144", "--kv-bits", "8", "--host", "0.0.0.0", "--port", "8000"]
