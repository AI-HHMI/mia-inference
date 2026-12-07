// Minimal Triton / KServe v2 client using the binary tensor extension (no JSON-encoded voxels).

/**
 * Run `model` on a float32 volume of `shape` (B, 1, X, Y, Z). Returns the raw bytes of
 * output `outName` plus its shape and datatype. Retries twice on server/network errors,
 * e.g. when another user's request briefly holds the GPU memory.
 */
export async function infer(baseUrl, model, outName, data, shape, { signal } = {}) {
  const header = new TextEncoder().encode(JSON.stringify({
    inputs: [{ name: "image", shape, datatype: "FP32", parameters: { binary_data_size: data.byteLength } }],
    outputs: [{ name: outName, parameters: { binary_data: true } }],
  }));
  const body = new Blob([header, data]);

  for (let attempt = 0; ; attempt++) {
    let res;
    try {
      res = await fetch(`${baseUrl}/v2/models/${model}/infer`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "Inference-Header-Content-Length": String(header.length) },
        body, signal,
      });
    } catch (err) {
      if (signal?.aborted || attempt >= 2) throw err;
      await sleep(2000 * (attempt + 1));
      continue;
    }
    if (res.ok) return parse(res);
    const detail = (await res.text().catch(() => "")).slice(0, 300);
    if (res.status < 500 || attempt >= 2) throw new Error(`Inference failed (${res.status}): ${detail}`);
    await sleep(2000 * (attempt + 1));
  }
}

async function parse(res) {
  const bytes = await res.arrayBuffer();
  const n = Number(res.headers.get("Inference-Header-Content-Length"));
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 0, n)));
  const out = meta.outputs[0];
  return { shape: out.shape, datatype: out.datatype, buffer: bytes.slice(n) };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
