# NVIDIA Triton Inference Server image serving the ai-hhmi `lmd-vitl-p8-*` models
# in model_repository/. Works with both `docker build` and `podman build`.
#
# Base image notes:
# - 25.06-pyt-python-py3 uses Ubuntu 24.04 / Python 3.12 / CUDA 12.9 (broad K8s driver compatibility).
# - Override TRITON_IMAGE at build time (e.g. 25.10-pyt-python-py3 for CUDA 13 / Driver 575+).
ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.06-pyt-python-py3
FROM ${TRITON_IMAGE}

# One mia-train commit for all models. 4e71956 is one commit after 0fe3872 (the affinity
# model's pin) and only changes src/algorithms/semantic_seg.py, which inference does not use.
ARG MIA_TRAIN_COMMIT=4e719562dcafc4761c3a30359899467af2ba38cb
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    MIA_TRAIN_COMMIT=${MIA_TRAIN_COMMIT} \
    MIA_TRAIN_SRC=/opt/mia-train/src \
    MODEL_WEIGHTS_ROOT=/weights \
    PYTHONPATH=/opt/mia-inference/src

# Ensure Python PyTorch is installed (the -pyt-python-py3 tag includes Triton's PyTorch/Python
# backends, but depending on release may not bundle the `torch` Python wheel), plus safetensors
# and huggingface_hub (used by scripts/download_weights.py, e.g. in the K8s initContainer).
RUN python3 -c "import torch" 2>/dev/null \
    || pip install torch --index-url "${TORCH_INDEX_URL}" \
 && pip install safetensors huggingface_hub

# Fetch only `src/` from AI-HHMI/mia-train at the pinned commit (no git required, and intentionally
# NOT pip-installed because its top-level module names like `models`/`layers` shadow other packages).
RUN mkdir -p /opt/mia-train \
 && curl -fsSL "https://github.com/AI-HHMI/mia-train/archive/${MIA_TRAIN_COMMIT}.tar.gz" \
    | tar -xz -C /opt/mia-train --strip-components=1 --wildcards "*/src/*"

# Shared model code, weight downloader, and the Triton model repository.
# Weights are mounted at runtime at /weights/<model name>/.
COPY src /opt/mia-inference/src
COPY scripts /opt/mia-inference/scripts
COPY model_repository /models
RUN mkdir -p /weights

EXPOSE 8000 8001 8002

ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models", "--rate-limit=execution_count"]
