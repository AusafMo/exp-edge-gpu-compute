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
COPY include /workspace/include
COPY src /workspace/src

# Fetch + verify BearSSL 0.6 and compile the C11 edge supervisor (`mgpu-daemon-linux`)
RUN mkdir -p /workspace/build && \
    curl -fsSL https://bearssl.org/bearssl-0.6.tar.gz -o /tmp/bearssl-0.6.tar.gz && \
    echo "6705bba1714961b41a728dfc5debbe348d2966c117649392f8c8139efc83ff14  /tmp/bearssl-0.6.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/bearssl-0.6.tar.gz -C /tmp && \
    make -C /tmp/bearssl-0.6 -j"$(nproc)" lib && \
    gcc -O3 -std=c11 -Wall -Wextra -I/workspace/include -I/tmp/bearssl-0.6/inc \
        /workspace/src/mgpu_phone_daemon.c /tmp/bearssl-0.6/build/libbearssl.a \
        -lpthread -lm -o /workspace/build/mgpu-daemon-linux && \
    rm -rf /tmp/bearssl-0.6 /tmp/bearssl-0.6.tar.gz

WORKDIR /workspace/forge
COPY forge/pyproject.toml forge/README.md ./
COPY forge/src ./src
COPY forge/configs ./configs
COPY forge/scripts ./scripts

RUN uv venv --python 3.12 /opt/venv && \
    . /opt/venv/bin/activate && \
    uv pip install -e ".[cuda]" && \
    python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

ENV PATH="/opt/venv/bin:/workspace/build:${PATH}"

ENTRYPOINT ["inkling-forge"]
CMD ["--help"]
