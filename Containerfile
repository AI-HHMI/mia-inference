# Minimal NVIDIA Triton Inference Server image for ai-hhmi/lmd-vitl-p8-cellmap-lvd
# Works with both `docker build` and `podman build`.
#
# Base image notes:
# - 25.06-pyt-python-py3 uses Ubuntu 24.04 / Python 3.12 / CUDA 12.9 (broad K8s driver compatibility).
# - Override TRITON_IMAGE at build time (e.g. 25.10-pyt-python-py3 for CUDA 13 / Driver 575+).
ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.06-pyt-python-py3
FROM ${TRITON_IMAGE}

ARG MIA_TRAIN_COMMIT=4e719562dcafc4761c3a30359899467af2ba38cb
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    MIA_TRAIN_SRC=/opt/mia-train/src \
    MODEL_WEIGHTS_DIR=/weights

# Ensure Python PyTorch is installed (the -pyt-python-py3 tag includes Triton's PyTorch/Python
# backends, but depending on release may not bundle the `torch` Python wheel) plus safetensors.
RUN python3 -c "import torch" 2>/dev/null \
    || pip install torch --index-url "${TORCH_INDEX_URL}" \
 && pip install safetensors

# Fetch only `src/` from AI-HHMI/mia-train at the pinned commit (no git required, and intentionally
# NOT pip-installed because its top-level module names like `models`/`layers` shadow other packages).
RUN mkdir -p /opt/mia-train \
 && curl -fsSL "https://github.com/AI-HHMI/mia-train/archive/${MIA_TRAIN_COMMIT}.tar.gz" \
    | tar -xz -C /opt/mia-train --strip-components=1 --wildcards "*/src/*"

# Copy Triton model repository (weights are mounted at runtime at /weights).
COPY model_repository /models
RUN mkdir -p /weights

EXPOSE 8000 8001 8002

ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models"]
