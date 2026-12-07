// Minimal Triton / KServe v2 client using the binary tensor extension (no JSON-encoded voxels).

/**
 * Run `model` on a float32 volume of `shape` (B, 1, X, Y, Z). `outputs` is one output name or a
 * list of them; returns { shape, datatype, buffer } for one name, or { name: {…} } for a list.
 * Retries twice on server/network errors, e.g. when another user's request briefly holds the
 * GPU memory.
 */
export async function infer(baseUrl, model, outputs, data, shape, { signal } = {}) {
  const names = Array.isArray(outputs) ? outputs : [outputs];
  const header = new TextEncoder().encode(JSON.stringify({
    inputs: [{ name: "image", shape, datatype: "FP32", parameters: { binary_data_size: data.byteLength } }],
    outputs: names.map((name) => ({ name, parameters: { binary_data: true } })),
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
    if (res.ok) {
      const result = await parse(res);
      return Array.isArray(outputs) ? result : result[outputs];
    }
    const detail = (await res.text().catch(() => "")).slice(0, 300);
    if (res.status < 500 || attempt >= 2) throw new Error(`Inference failed (${res.status}): ${detail}`);
    await sleep(2000 * (attempt + 1));
  }
}

/** Names of the outputs `model` offers (from its metadata), cached per server and model. */
const outputCache = new Map();
export function modelOutputs(baseUrl, model) {
  const key = `${baseUrl}|${model}`;
  if (!outputCache.has(key)) {
    const names = fetch(`${baseUrl}/v2/models/${model}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Model metadata: ${r.status}`))))
      .then((meta) => new Set((meta.outputs ?? []).map((o) => o.name)));
    names.catch(() => outputCache.delete(key));
    outputCache.set(key, names);
  }
  return outputCache.get(key);
}

/** Binary response: JSON header, then each output's bytes in order. */
async function parse(res) {
  const bytes = await res.arrayBuffer();
  const n = Number(res.headers.get("Inference-Header-Content-Length"));
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 0, n)));
  const result = {};
  let offset = n;
  for (const out of meta.outputs) {
    const size = out.parameters?.binary_data_size ?? bytes.byteLength - offset;
    result[out.name] = { shape: out.shape, datatype: out.datatype, buffer: bytes.slice(offset, offset + size) };
    offset += size;
  }
  return result;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
