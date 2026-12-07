# mia-inference

NVIDIA Triton Inference Server for the MIA AI@HHMI foundation models.

| Triton model | HF weights | Input | Output |
|---|---|---|---|
| `cellmap_vitl` | [ai-hhmi/lmd-vitl-p8-cellmap-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-cellmap-lvd) | `image` FP32 (B, 1, X, Y, Z) in [0, 1], native voxel size (2–4 nm) | `labels` UINT8 (B, X, Y, Z): CellMap class IDs 0–74 |
| `affinity_vitl` | [ai-hhmi/lmd-vitl-p8-affinity-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd) | `image` FP32 (B, 1, X, Y, Z) in [0, 1], 8 nm isotropic | `affinities` FP16 (B, 6, X, Y, Z): sigmoid affinities for offsets (1,0,0) (0,1,0) (0,0,1) (10,0,0) (0,10,0) (0,0,10) |

X, Y and Z must be multiples of 8. Axes are ordered (x, y, z); arrays stored (z, y, x), as
OME-Zarr and N5 volumes usually are, need `array.transpose(2, 1, 0)`.

## Endpoints

The server speaks the standard Triton / KServe v2 protocol on three ports:

| Port | Protocol | Use |
|---|---|---|
| 8000 | HTTP/REST | health, metadata, inference (`tritonclient.http`, `curl`, browser) |
| 8001 | gRPC | same API over gRPC (`tritonclient.grpc`); faster for large volumes |
| 8002 | HTTP | Prometheus metrics at `/metrics` |

Main HTTP routes (`<model>` is `cellmap_vitl` or `affinity_vitl`):

| Method | Route | Returns |
|---|---|---|
| GET | `/v2/health/live` | 200 if the server process is up |
| GET | `/v2/health/ready` | 200 once all models are loaded (used by the K8s probes) |
| GET | `/v2/models/<model>/ready` | 200 if that model is loaded |
| GET | `/v2/models/<model>` | input/output names, shapes and datatypes |
| GET | `/v2/models/<model>/config` | the model's full config (from `config.pbtxt`) |
| POST | `/v2/models/<model>/infer` | run inference (JSON or binary tensor body; see `examples/`) |
| POST | `/v2/repository/index` | all models in the repository and their state |

```bash
curl -s localhost:8000/v2/models/affinity_vitl | python -m json.tool
```

## Layout

```text
.
├── Containerfile                  # Triton + PyTorch + mia-train/src + src/ (no weights baked in)
├── src/mia_triton/                # Shared server-side code (on PYTHONPATH in the image)
│   ├── network.py                 #   ViT encoder + UNETR head, load config.json/model.safetensors
│   └── base.py                    #   DenseVolumeModel: loading, validation, bf16 autocast, errors
├── model_repository/              # Triton model repository (copied to /models)
│   ├── cellmap_vitl/
│   │   ├── config.pbtxt           #   I/O spec + hf_repo_id
│   │   └── 1/model.py             #   postprocess: argmax -> uint8 labels
│   └── affinity_vitl/
│       ├── config.pbtxt
│       └── 1/model.py             #   postprocess: sigmoid -> fp16 affinities
├── scripts/download_weights.py    # Fetch weights for all (or some) models into weights/<model>/
├── examples/                      # Client examples, one per model
├── weights/<model>/               # config.json + model.safetensors (git-ignored)
├── frontend/                      # "MIA AI@HHMI Model Hub" page for Fileglancer (see section 5)
│   ├── src/                       #   OME-Zarr I/O, tiling + Triton client, Neuroglancer bridge
│   ├── nginx.conf.template        #   serves page + Neuroglancer, proxies /v2/models/* to Triton
│   └── Containerfile              #   page + pinned Neuroglancer build + nginx
├── k8s/deployment.yaml            # Deployment (weights initContainer, /dev/shm, probes) + Service
└── k8s/frontend.yaml              # Frontend Deployment + Service + Ingress
```

## 1. Build the image

```bash
docker build -f Containerfile -t mia-inference:latest .
# or: podman build -f Containerfile -t mia-inference:latest .
```

To target CUDA 13 / Driver 575+ nodes, add
`--build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-pyt-python-py3`.

## 2. Download weights

```bash
pip install ".[weights]"
python scripts/download_weights.py                  # all models (~1.2 GB each)
python scripts/download_weights.py affinity_vitl    # or only some
```

Each model's weights end up in `weights/<model name>/`. Models already present are skipped.

## 3. Run locally

```bash
docker run --rm --gpus all --shm-size=2g \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/weights:/weights:ro" \
  mia-inference:latest
```

All models in `model_repository/` are loaded. To serve only some:

```bash
docker run ... mia-inference:latest \
  --model-repository=/models --model-control-mode=explicit --load-model=cellmap_vitl \
  --rate-limit=execution_count
```

Check readiness and send test requests:

```bash
curl -i http://localhost:8000/v2/health/ready
pip install .
python examples/cellmap.py
python examples/affinity.py
```

The examples send random noise, so the outputs only show that the pipeline works.

## 4. Deploy to Kubernetes

1. Push the image to your registry and update both `image:` fields in `k8s/deployment.yaml`.
2. (Optional) Replace the `emptyDir` on `model-weights` with a `PersistentVolumeClaim` so weights
   aren't re-downloaded on every pod restart.
3. `kubectl apply -f k8s/deployment.yaml`

The initContainer runs `scripts/download_weights.py` from the same image, so it fetches weights for
every model in the image.

## 5. Segment from Fileglancer

`frontend/` adds a **MIA AI@HHMI Model Hub** button next to Fileglancer's viewer buttons for OME-Zarr
images. It opens a page with the dataset in Neuroglancer and a side panel: pick a model, place the
yellow crop box (or draw one), name the layer, press **Segment**. The crop is cut into overlapping
256³ tiles, run on Triton, stitched, and saved through Fileglancer as a new OME-Zarr layer in the
opened folder, which then appears in Neuroglancer (and again whenever the dataset is reopened).

| Model | Resolution used | Max crop | Saved as |
|---|---|---|---|
| `cellmap_vitl` | finest level ≥ 2 nm | 512³ | label image `labels/<name>`: uint8 class IDs, with class names in Neuroglancer |
| `affinity_vitl` | level closest to 8 nm | 256³ | image `predictions/<name>`: 6 uint8 channels (affinity × 255) for offsets x, y, z at 1 and 10 voxels; x, y, z at 1 shown as RGB |

Models, their names, info-card text and Hugging Face links are defined in `frontend/src/models.js`.

Everything runs in the browser; the container is static files plus nginx. The page reads the image
through its data link, sends tiles to Triton through nginx (same origin, so no CORS), and writes
results with the user's own Fileglancer session ([Fileglancer programmatic
API](https://github.com/JaneliaSciComp/fileglancer/blob/main/docs/ProgrammaticAPI.md)), so files are
created with the user's ownership and permissions. Nothing is stored on the server.

**Deploy**

```bash
docker build -f frontend/Containerfile -t YOUR_REGISTRY/mia-frontend:latest frontend/
docker push YOUR_REGISTRY/mia-frontend:latest
# set the image and hostname in k8s/frontend.yaml, then:
kubectl apply -f k8s/frontend.yaml
```

The frontend must be served over HTTPS under the same registrable domain as Fileglancer (e.g.
`mia.int.janelia.org` next to `fileglancer.int.janelia.org`), because saving relies on Fileglancer's
same-site session cookie.

**Fileglancer configuration** (by its admins):

```yaml
# viewers.config.yaml (FGC_VIEWERS_CONFIG): add to the existing list
viewers:
  - manifest_url: "https://mia.int.janelia.org/fileglancer-viewer.yaml"
    label: "MIA AI@HHMI Model Hub"

# config.yaml: allow the page to save through the API
api_allowed_origins:
  - https://mia.int.janelia.org
```

Until the button exists, open `https://<frontend>/?url=<data link>` directly.

**Several users:** each browser sends one tile at a time, so Triton's queue interleaves users and
everyone progresses. `--rate-limit=execution_count` with the `rate_limiter` in each `config.pbtxt`
makes the two models take turns on the GPU instead of running at once and running out of memory.

**Try it locally**

`frontend/dev/run.sh` builds the image and runs it next to a stand-in for Fileglancer's API
(`frontend/dev/fileglancer_mock.py`: no login, writes like Fileglancer would). Saving to the real
Fileglancer needs the deployed, same-site hostname.

```bash
# an OME-Zarr folder: results go into <folder>/labels/, or ./mia-dev-output/ if you can't write there
frontend/dev/run.sh /path/to/image.zarr http://<triton-host>:8000
# or a public one: results go to ./mia-dev-output/
frontend/dev/run.sh https://janelia-cosem-datasets.s3.amazonaws.com/jrc_hela-2/jrc_hela-2.zarr/recon-1/em/fibsem-uint8 http://<triton-host>:8000
```

Open the printed `http://localhost:8080/?url=…` link. On a remote machine, forward ports 8080 and
9000 first (VS Code's Ports tab, or `ssh -L 8080:localhost:8080 -L 9000:localhost:9000 <host>`).

## Adding a model

For another `lmd-vitl-p8-*`-style model (DINOv3 ViT encoder + UNETR head):

1. Create `model_repository/<name>/config.pbtxt`: copy an existing one, set `name`, the output
   tensor and the `hf_repo_id` parameter.
2. Create `model_repository/<name>/1/model.py`: subclass `DenseVolumeModel`, set `output_name`
   and implement `postprocess(logits)`.
3. `python scripts/download_weights.py <name>` and rebuild the image.
4. To offer it in the Fileglancer page, add an entry to `frontend/src/models.js`: its name, layer
   prefix, the description and details for its info card, its Hugging Face repo, and how it runs
   (output tensor, kind, resolution, largest crop). The fields are documented at the top of the file.

All models share one mia-train checkout (`MIA_TRAIN_COMMIT` in the Containerfile). Check that a new
model's `load_with_mia_train_commit` (in its `config.json`) is compatible. For a different
architecture, add a loader next to `src/mia_triton/network.py`.

Each model gets its own Python backend process and GPU memory. Concurrent 256³ requests to several
models on one GPU add up, so size the GPU accordingly.
