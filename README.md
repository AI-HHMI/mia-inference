# mia-inference

Serve the MIA AI@HHMI foundation models, and run them on your own data:

- **Triton server** (`Containerfile`, `model_repository/`): runs the models on a GPU.
- **MIA Model Hub** (`frontend/`): a web app for model inference.

**Example:** [hemibrain ellipsoid body crop in the MIA Model Hub](https://mia-hub.int.janelia.org/?url=https%3A%2F%2Ffileglancer.int.janelia.org%2Ffiles%2Fye_EW4Ol-pQvOtH8%2Fgroups%2Fmiaai%2Fmiaai%2Flmd-v0.0.1%2Fdata%2Fem-drosophila-flyem-hemibrain%2Fcrop-001_EllipsoidBody_x24000_y23000_z17000.zarr%2Fraw)
(Janelia network).

A shared server runs at `https://mia-hub.int.janelia.org/`.

## Models

| Model | Weights | Voxel size | Predicts |
|---|---|---|---|
| `cellmap_vitl` | [lmd-vitl-p8-cellmap-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-cellmap-lvd) | 2, 4 or 8 nm | 75 CellMap organelle classes |
| `affinity_vitl` | [lmd-vitl-p8-affinity-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd) | 8 nm | neuron affinities (6 channels) |

Both take one fp32 channel in [0, 1], axes (x, y, z), sides a multiple of 8. Tensor details are in
each model's `config.pbtxt`. Python examples: `pip install .`, then `python examples/cellmap.py`
or `examples/affinity.py`.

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

Try it at https://mia-hub.int.janelia.org/. 

**Try it locally** against a stand-in for Fileglancer. Open the link the script prints; on a remote
machine, forward ports 8080 and 9000 first.

```bash
frontend/dev/run.sh /path/to/image.zarr [TRITON_URL]   # default: the shared server
```

Results go into the folder, or into `./mia-dev-output/` for a read-only folder or a URL.
```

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
