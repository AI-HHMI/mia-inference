import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient("localhost:8000")

# (B, 1, X, Y, Z), float32 in [0, 1], spatial dims multiples of 8
x = np.random.rand(1, 1, 256, 256, 256).astype(np.float32)

inp = httpclient.InferInput("image", x.shape, "FP32")
inp.set_data_from_numpy(x)

resp = client.infer("cellmap_vitl", inputs=[inp])
labels = resp.as_numpy("labels")  # (1, 256, 256, 256), uint8 CellMap class IDs
print(labels.shape, labels.dtype, np.unique(labels))