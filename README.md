# Minimal Triton Server for `ai-hhmi/lmd-vitl-p8-cellmap-lvd`

Minimal NVIDIA Triton Inference Server setup wrapping `ai-hhmi/lmd-vitl-p8-cellmap-lvd` via the Triton Python backend, with weights mounted at runtime.

## Layout

```text
.
├── Containerfile                                  # Triton + PyTorch + mia-train/src (no weights baked in)
├── k8s/
│   └── deployment.yaml                            # Minimal K8s Deployment (initContainer, /dev/shm, probes) + Service
└── model_repository/
    └── cellmap_vitl/
        ├── config.pbtxt                           # image: FP32 (B,1,X,Y,Z) -> labels: UINT8 (B,X,Y,Z)
        └── 1/
            └── model.py                           # SemanticNet wrapper (bf16 autocast + argmax)
```

## 1. Build the Image

```bash
docker build -f Containerfile -t triton-cellmap-vitl:latest .
# or with podman:
podman build -f Containerfile -t triton-cellmap-vitl:latest .
```

To target CUDA 13 / Driver 575+ nodes, override the base image tag:

```bash
docker build -f Containerfile \
  --build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-pyt-python-py3 \
  -t triton-cellmap-vitl:latest .
```

## 2. Test Locally

Download weights once into a local directory:

```bash
python3 -c '
from huggingface_hub import hf_hub_download
for f in ("config.json", "model.safetensors"):
    hf_hub_download("ai-hhmi/lmd-vitl-p8-cellmap-lvd", filename=f, local_dir="./weights")
'
```

Run Triton (note `--shm-size=2g` for 3D tensor IPC):

```bash
docker run --rm --gpus all --shm-size=2g \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/weights:/weights:ro" \
  triton-cellmap-vitl:latest
```

Check readiness:

```bash
curl -i http://localhost:8000/v2/health/ready
```

Send a test inference request (`pip install tritonclient[http] numpy`):

```python
import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient("localhost:8000")

# (B, 1, X, Y, Z), float32 in [0, 1], spatial dims multiples of 8
x = np.random.rand(1, 1, 128, 128, 128).astype(np.float32)

inp = httpclient.InferInput("image", x.shape, "FP32")
inp.set_data_from_numpy(x)

resp = client.infer("cellmap_vitl", inputs=[inp])
labels = resp.as_numpy("labels")  # (1, 128, 128, 128), uint8 CellMap class IDs
print(labels.shape, labels.dtype, np.unique(labels))
```

## 3. Deploy to Kubernetes

1. Push the image to your container registry and update `image:` in `k8s/deployment.yaml`.
2. (Optional) Replace the `emptyDir` on `model-weights` with a `PersistentVolumeClaim` to avoid re-downloading the 1.22 GB weights on pod restarts.
3. Apply:

```bash
kubectl apply -f k8s/deployment.yaml
```
