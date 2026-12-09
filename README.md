# mia-inference

Serve the MIA AI@HHMI foundation models, and run them on your own data from
[Fileglancer](https://fileglancer-docs.janelia.org/):

- **Triton server** (`Containerfile`, `model_repository/`): runs the models on a GPU.
- **MIA Model Hub** (`frontend/`): a web app that opens a dataset from its Fileglancer data link,
  shows it in Neuroglancer, runs a model on a crop you pick, shows the result as a new layer, and
  saves it on request: into the dataset's folder or any other folder you can write to.

```text
Fileglancer data link ──▶ MIA Model Hub (browser) ── /v2/models/* ──▶ Triton (GPU)
          ▲                       │
          └── saved as the user ◀─┘  (Fileglancer API, user's own session)
```

A shared server runs at `http://mia-hub.int.janelia.org:8000`.

## Models

| Triton model | Weights | Voxel size | Output |
|---|---|---|---|
| `cellmap_vitl` | [lmd-vitl-p8-cellmap-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-cellmap-lvd) | 2, 4 or 8 nm | `labels` uint8 (B, X, Y, Z): CellMap class IDs 0–74. On request, `top_classes` / `top_probs` uint8 (B, 3, X, Y, Z): the 3 likeliest classes and their probabilities × 255 |
| `affinity_vitl` | [lmd-vitl-p8-affinity-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd) | 8 nm | `affinities` fp16 (B, 6, X, Y, Z), offsets (1,0,0) (0,1,0) (0,0,1) (10,0,0) (0,10,0) (0,0,10) |

Input: `image` fp32 (B, 1, X, Y, Z), intensities in [0, 1], X, Y, Z multiples of 8. Axes are
(x, y, z), so OME-Zarr arrays stored (z, y, x) need `transpose(2, 1, 0)`. Python clients:
`pip install .`, then `python examples/cellmap.py` or `examples/affinity.py` (shared server by
default; `--url` for another).

## Triton server

```bash
docker build -f Containerfile -t mia-inference .
pip install ".[weights]" && python scripts/download_weights.py     # weights/<model>/, ~1.2 GB each
docker run --rm --gpus all --shm-size=2g -p 8000-8002:8000-8002 -v "$PWD/weights:/weights:ro" mia-inference
python examples/cellmap.py --url localhost:8000                    # random input: checks the pipeline
```

- **Pinned weights**: each `config.pbtxt` names a Hugging Face commit (`hf_revision`). The
  downloader records it in `weights/<model>/REVISION`, and the server refuses weights from another
  commit. For a new model version: change `hf_revision`, download, release.
- **GPU memory**: a 256³ request takes 10–12 GiB. Models take turns on the GPU
  (`--rate-limit=execution_count` plus each config's `rate_limiter`), so users queue instead of
  running out of memory.
- **API**: Triton / KServe v2: HTTP on 8000, gRPC on 8001, Prometheus metrics on 8002.
- **CUDA 13 / driver 575+**: build with `--build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-pyt-python-py3`.
- **Kubernetes**: `kubectl apply -f k8s/deployment.yaml`. An initContainer downloads the weights;
  use a PersistentVolumeClaim instead of the `emptyDir` to keep them across restarts.

## MIA Model Hub

Open the Model Hub with `?url=<data link>`, or paste a Fileglancer data link into it. Pick a
model, place the crop box (or draw one in Neuroglancer), name the layer and press **Segment**.
The crop is preprocessed for the model, cut into overlapping 256³ tiles, run on Triton and
blended, and the result appears as a layer right away. It is held in the browser (Cache Storage,
served by a service worker, so the page needs HTTPS or localhost) until you press **Save** under
Results. By default Save writes `labels/<name>` (classes) or `predictions/<name>` (affinities)
into the dataset. Any other path becomes a standalone OME-Zarr that lines up with the dataset.
Everything runs in the browser: the page reads through the Fileglancer data link and writes through Fileglancer's
[API](https://github.com/JaneliaSciComp/fileglancer/blob/main/docs/ProgrammaticAPI.md) as the
logged-in user. The container only serves the page and forwards inference requests.

Each model's name, description, preprocessing (resolution, intensity) and tiling are set in
[`frontend/src/models.js`](frontend/src/models.js), whose fields are documented at the top.

**Try it locally** against a stand-in for Fileglancer. Open the link the script prints; on a remote
machine, forward ports 8080 and 9000 first.

```bash
frontend/dev/run.sh /path/to/image.zarr [TRITON_URL]   # default: the shared server
```

Results go into the folder, or into `./mia-dev-output/` for a read-only folder or a URL.

**Deploy**: `kubectl apply -f k8s/frontend.yaml` serves it at `https://mia-hub.int.janelia.org`. It
must use HTTPS on Fileglancer's domain, because saving uses Fileglancer's same-site session
cookie. For saving to work, the Fileglancer admins must also add the Model Hub to Fileglancer's
`config.yaml`:

```yaml
api_allowed_origins:
  - https://mia-hub.int.janelia.org
```

## Releases

A version tag on `master` builds both images and pushes them to GHCR
([release.yml](.github/workflows/release.yml)):

```bash
git tag v0.2.0 && git push origin v0.2.0
```

This publishes `ghcr.io/ai-hhmi/mia-inference` and `ghcr.io/ai-hhmi/mia-inference-frontend` as
`0.2.0`, `0.2` and `latest`. Pre-releases (`v0.2.0-rc1`) never become `latest`. Deploy a fixed version.

## Adding a model

For another `lmd-vitl-p8-*` model (DINOv3 ViT + UNETR head):

1. `model_repository/<name>/config.pbtxt`: copy an existing one; set `name`, the outputs,
   `hf_repo_id` and `hf_revision`.
2. `model_repository/<name>/1/model.py`: subclass `DenseVolumeModel`, set `output_name` and
   implement `postprocess(logits, requested)`, returning a tensor, or a dict of tensors for several
   outputs.
3. Run `python scripts/download_weights.py <name>`, then rebuild the image.
4. To offer it in the Model Hub, add it to `frontend/src/models.js`.

All models share one mia-train commit (`MIA_TRAIN_COMMIT` in the `Containerfile`). Check that it
matches the new model's `load_with_mia_train_commit` in its `config.json`.
