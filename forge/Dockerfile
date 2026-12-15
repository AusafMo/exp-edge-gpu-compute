# Reproducible GPU Container for Inkling-Forge v2 (Zero-Hardcoding Multi-Turn SFT + GRPO + Industry Eval)
# Build from repository root:
#   docker build -f forge/Dockerfile -t inkling-forge:v2 .
# Run full 6-pillar Industry Benchmark Suite:
#   docker run --gpus all inkling-forge:v2 bench-industry \
#     --label "Inkling-2-Distill-Qwen3.5-2B-v2" --slug "inkling_2b_v2" --out-json /workspace/industry_2b.json

FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git curl ca-certificates python3 python3-venv python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install uv for deterministic fast dependency installation
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /workspace
COPY third_party/bearssl-0.6.tar.gz /workspace/bearssl-0.6.tar.gz
COPY include /workspace/include
COPY src /workspace/src

# Compile pure-C11 BearSSL + Rechen-Q64 edge supervisor (`mgpu-daemon-linux`, ~220 KB)
RUN mkdir -p /workspace/build && \
    tar -xzf /workspace/bearssl-0.6.tar.gz -C /workspace && \
    make -C /workspace/bearssl-0.6 -j"$(nproc)" build/libbearssl.a && \
    gcc -O3 -std=c11 -I/workspace/include -I/workspace/bearssl-0.6/inc \
        /workspace/src/mgpu_phone_daemon.c /workspace/bearssl-0.6/build/libbearssl.a \
        -lpthread -lm -o /workspace/build/mgpu-daemon-linux && \
    rm -rf /workspace/bearssl-0.6 /workspace/bearssl-0.6.tar.gz

WORKDIR /workspace/forge
COPY forge/pyproject.toml forge/README.md ./
COPY forge/src ./src
COPY forge/configs ./configs
COPY forge/scripts ./scripts

RUN uv venv --python 3.12 /opt/venv && \
    . /opt/venv/bin/activate && \
    uv pip install -e ".[cuda]"

ENV PATH="/opt/venv/bin:/workspace/build:${PATH}"

ENTRYPOINT ["inkling-forge"]
CMD ["--help"]
