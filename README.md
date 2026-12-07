# mia-inference

Serve the MIA AI@HHMI foundation models, and run them on your own data from
[Fileglancer](https://fileglancer-docs.janelia.org/):

- **Triton server** (`Containerfile`, `model_repository/`): an NVIDIA Triton Inference Server that
  runs the models on a GPU.
- **MIA Model Hub** (`frontend/`): a web page that opens from a button in Fileglancer, shows the
  dataset in Neuroglancer, runs a model on a crop you pick, and saves the result as a new layer in
  the dataset's folder.

```text
Fileglancer ── button ──▶ MIA Model Hub (browser) ── /v2/models/* ──▶ Triton (GPU)
     ▲                          │
     └── result saved as the ◀──┘  (Fileglancer API, user's own session)
         logged-in user
```

A shared server runs inside Janelia at `http://mia-hub.int.janelia.org:8000`
(`curl -i http://mia-hub.int.janelia.org:8000/v2/health/ready`).

## Models

| Triton model | Weights | Input | Server output | Saved by the Model Hub |
|---|---|---|---|---|
| `cellmap_vitl` | [lmd-vitl-p8-cellmap-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-cellmap-lvd) | the data's own voxel size, 2–8 nm | `labels` uint8 (B, X, Y, Z): CellMap class IDs 0–74; on request also `top_classes` / `top_probs` uint8 (B, 3, X, Y, Z): the 3 most likely classes and their softmax probabilities × 255 | label image `labels/<name>` with class names |
| `affinity_vitl` | [lmd-vitl-p8-affinity-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd) | 8 nm isotropic | `affinities` fp16 (B, 6, X, Y, Z): sigmoid affinities, offsets (1,0,0) (0,1,0) (0,0,1) (10,0,0) (0,10,0) (0,0,10) | image `predictions/<name>`: 6 uint8 channels, shown as RGB |

Both take `image` fp32 (B, 1, X, Y, Z) with intensities in [0, 1] and X, Y, Z multiples of 8.
Axes are (x, y, z): arrays stored (z, y, x), as OME-Zarr usually is, need `transpose(2, 1, 0)`.

## Layout

```text
├── Containerfile              Triton image: PyTorch, mia-train/src, src/ (weights mounted at runtime)
├── src/mia_triton/            model loading (network.py), shared Triton model class (base.py)
├── model_repository/<model>/  config.pbtxt (I/O, weights repo) + 1/model.py (postprocessing)
├── scripts/download_weights.py
├── examples/                  Python clients, one per model
├── frontend/                  MIA Model Hub
│   ├── src/models.js          the models the page offers: names, info text, links, settings
│   ├── src/                   OME-Zarr I/O, tiling + Triton client, Neuroglancer bridge
│   ├── nginx.conf.template    serves the page + Neuroglancer, forwards /v2/models/* to Triton
│   ├── Containerfile          page + pinned Neuroglancer build + nginx
│   └── dev/                   run.sh + a stand-in for Fileglancer, for local testing
├── k8s/                       deployment.yaml (Triton), frontend.yaml (Model Hub)
└── .github/workflows/         release.yml: builds and pushes both images on a version tag
```

## Triton server

**Build and get weights**

```bash
docker build -f Containerfile -t mia-inference:latest .     # or podman
pip install ".[weights]"
python scripts/download_weights.py                           # all models into weights/<model>/ (~1.2 GB each)
```

For CUDA 13 / driver 575+ nodes, build with
`--build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-pyt-python-py3`.

**Run locally**

```bash
docker run --rm --gpus all --shm-size=2g -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/weights:/weights:ro" mia-inference:latest

curl -i localhost:8000/v2/health/ready
pip install . && python examples/cellmap.py --url localhost:8000   # random input: checks the pipeline, not the output
```

To serve only some models, append
`--model-repository=/models --model-control-mode=explicit --load-model=cellmap_vitl --rate-limit=execution_count`.

**Deploy to Kubernetes**: set the two `image:` fields in `k8s/deployment.yaml`, then
`kubectl apply -f k8s/deployment.yaml`. An initContainer downloads the weights; swap the
`model-weights` `emptyDir` for a PersistentVolumeClaim to keep them across restarts.

**API**: standard Triton / KServe v2. Port 8000 is HTTP (health, metadata, inference), 8001 gRPC
(faster for large volumes), 8002 Prometheus metrics at `/metrics`. Useful routes:
`/v2/health/ready`, `/v2/models/<model>` (inputs and outputs), `/v2/models/<model>/infer`.

**GPU memory**: a 256³ request takes about 10–12 GiB. With `--rate-limit=execution_count` (the
default command) and the `rate_limiter` in each `config.pbtxt`, models take turns on the GPU, so
concurrent users queue instead of running out of memory.

## MIA Model Hub

In Fileglancer, an OME-Zarr image gets a **MIA AI@HHMI Model Hub** button next to the viewer
buttons. The page it opens shows the image in Neuroglancer with a side panel:

1. Pick a model. **About** describes it and links to its Hugging Face page.
2. Place the yellow crop box: a size and **Move to view center**, or draw one in Neuroglancer.
3. Name the layer and press **Segment**. A progress bar follows the tiles.

The crop is preprocessed for the chosen model, cut into overlapping 256³ tiles, run on Triton,
stitched, and saved in the opened folder (see [Models](#models)). The new layer appears in
Neuroglancer, and again whenever the dataset is reopened.

**Preprocessing per model**: each model's `input` section in `frontend/src/models.js` says what it
expects; `frontend/src/preprocess.js` turns that into a plan for the dataset (shown in the Region
step) and applies it to every tile, always in the order channel → resolution → intensity → invert.

```js
input: {
  channel: 0,
  resolution: { voxelNm: [8], otherwise: "resample", maxAnisotropy: 3 },
  intensity: { uint8: { divide: 255 }, default: { percentiles: [0.1, 99.9] } },
}
```

- `resolution`: a level with one of the `voxelNm` sizes (isotropic, ±2%) is used as is; otherwise
  the data is resampled to the closest size (`"resample"`), the closest level is used with a
  warning (`"nearest-level"`), or the model refuses (`"refuse"`). Data more anisotropic than
  `maxAnisotropy` is refused. Results are saved on the grid the model ran on.
- `intensity`: by data type, with `"default"` for the rest: `{ divide: n }`, `{ range: [min, max] }`
  or `{ percentiles: [p0, p1] }` (from a coarse level of the dataset). New methods go in
  `INTENSITY_METHODS` in `preprocess.js`.

**Tiling per model**: `tiling: { size, stride, blend }` in `models.js`. Windows are always `size`
voxels (256, the models' native input) and move inward at the dataset's edges. With
`blend: "linear"` overlapping windows are averaged with weights that rise linearly from each
window's faces to its centre, as on the model cards: affinities directly, class models through
the server's `top_classes` / `top_probs` (the winning class per voxel after averaging). With
`"none"`, or on a server without those outputs, each window keeps only its central `stride`³ core.

Everything runs in the browser; the container only serves static files and forwards inference
requests. The page reads the image through its Fileglancer data link and saves results through
Fileglancer's [programmatic API](https://github.com/JaneliaSciComp/fileglancer/blob/main/docs/ProgrammaticAPI.md)
with the user's own session, so files belong to the user. Nothing is stored on the server.

**Try it locally**: `frontend/dev/run.sh` builds the image and starts it next to a stand-in for
Fileglancer (no login). Open the link it prints.

```bash
frontend/dev/run.sh /path/to/image.zarr
frontend/dev/run.sh https://janelia-cosem-datasets.s3.amazonaws.com/jrc_hela-2/jrc_hela-2.zarr/recon-1/em/fibsem-uint8
```

Both use the shared server at `http://mia-hub.int.janelia.org:8000`; pass another Triton URL as the second
argument, e.g. `http://localhost:8000` for your own.

Results go into the image folder, or into `./mia-dev-output/<dataset>/` for a URL or a folder you can't write
to. On a remote machine, forward ports 8080 and 9000 first (VS Code's Ports tab, or
`ssh -L 8080:localhost:8080 -L 9000:localhost:9000 <host>`).

**Deploy**

```bash
kubectl apply -f k8s/frontend.yaml      # after setting its hostname; the image comes from a release
```

Serve it over HTTPS on the same registrable domain as Fileglancer (e.g. `mia.int.janelia.org`
next to `fileglancer.int.janelia.org`): saving relies on Fileglancer's same-site session cookie.
Fileglancer's admins then add:

```yaml
# viewers.config.yaml (FGC_VIEWERS_CONFIG), added to the existing list
viewers:
  - manifest_url: "https://mia.int.janelia.org/fileglancer-viewer.yaml"
    label: "MIA AI@HHMI Model Hub"

# config.yaml
api_allowed_origins:
  - https://mia.int.janelia.org
```

Until then, open `https://<host>/?url=<data link>` directly.

## Releases

Pushing a version tag on `master` builds both images and pushes them to the GitHub container
registry ([.github/workflows/release.yml](.github/workflows/release.yml)):

```bash
git tag v0.2.0 && git push origin v0.2.0
```

| Image | Tags |
| --- | --- |
| `ghcr.io/ai-hhmi/mia-inference` (Triton + models) | `0.2.0`, `0.2`, `latest` |
| `ghcr.io/ai-hhmi/mia-inference-frontend` (Model Hub) | `0.2.0`, `0.2`, `latest` |

A pre-release tag such as `v0.2.0-rc1` is pushed only as `0.2.0-rc1`, not as `latest`. Tags on
commits that aren't on `master` are refused. Deploy a fixed version (`:0.2.0`) rather than `:latest`.

## Adding a model

For another `lmd-vitl-p8-*` model (DINOv3 ViT encoder + UNETR head):

1. `model_repository/<name>/config.pbtxt`: copy an existing one; set `name`, the output tensor and
   `hf_repo_id`.
2. `model_repository/<name>/1/model.py`: subclass `DenseVolumeModel`, set `output_name`, implement
   `postprocess(logits, requested)`: return the output tensor, or a dict of tensors for several
   outputs (`requested` is the set of outputs the client asked for).
3. `python scripts/download_weights.py <name>` and rebuild the image.
4. To offer it in the Model Hub, add an entry to `frontend/src/models.js` (fields documented at the
   top of the file).

All models share one mia-train checkout (`MIA_TRAIN_COMMIT` in the `Containerfile`); check a new
model's `load_with_mia_train_commit` in its `config.json`. For another architecture, add a loader
next to `src/mia_triton/network.py`.
