"""Send a volume to `cellmap_vitl` and get one CellMap class ID per voxel."""

import argparse

import numpy as np
import tritonclient.http as httpclient

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="mia-hub.int.janelia.org:8000", help="Triton server (host:port)")
args = parser.parse_args()

client = httpclient.InferenceServerClient(args.url)

# (B, 1, X, Y, Z), float32 in [0, 1], spatial dims multiples of 8.
# Random noise gives meaningless labels; use real EM data for real predictions.
x = np.random.rand(1, 1, 128, 128, 128).astype(np.float32)

inp = httpclient.InferInput("image", x.shape, "FP32")
inp.set_data_from_numpy(x)

resp = client.infer("cellmap_vitl", inputs=[inp], outputs=[httpclient.InferRequestedOutput("labels")])
labels = resp.as_numpy("labels")  # (1, 128, 128, 128), uint8 CellMap class IDs
print(labels.shape, labels.dtype, np.unique(labels))
