"""Send a volume to `affinity_vitl` and get 6 affinity channels per voxel."""

import argparse

import numpy as np
import tritonclient.http as httpclient

# Channel c predicts whether voxel v and v + OFFSETS[c] (in x, y, z voxels) belong to the same object.
OFFSETS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 0, 0), (0, 10, 0), (0, 0, 10)]

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="mia-hub.int.janelia.org:8000", help="Triton server (host:port)")
args = parser.parse_args()

client = httpclient.InferenceServerClient(args.url)

# (B, 1, X, Y, Z), 8 nm isotropic voxels, float32 in [0, 1], spatial dims multiples of 8.
x = np.random.rand(1, 1, 128, 128, 128).astype(np.float32)

inp = httpclient.InferInput("image", x.shape, "FP32")
inp.set_data_from_numpy(x)

resp = client.infer("affinity_vitl", inputs=[inp])
affinities = resp.as_numpy("affinities")  # (1, 6, 128, 128, 128), float16 in [0, 1]
print(affinities.shape, affinities.dtype)
for offset, channel in zip(OFFSETS, affinities[0]):
    print(f"offset {offset}: mean affinity {channel.astype(np.float32).mean():.3f}")
