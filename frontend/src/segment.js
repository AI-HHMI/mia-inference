// Segment a crop: overlapping tiles -> Triton -> stitched result (array axis order, C order).
import { infer } from "./triton.js";

const TILE = 256;   // model input edge (voxels)
const MARGIN = 32;  // context on each side, discarded after inference
const CORE = TILE - 2 * MARGIN;

/**
 * crop: { start, stop } in voxels of `level`, spatial axes in array order.
 * Returns { data, channels?, summary, segmentNames?, properties? }:
 *   semantic:   data = class ID per voxel (uint8, crop shape)
 *   affinities: data = model.channels.length channels of affinity × 255 (uint8, channel first)
 */
export async function segment({ img, level, model, crop, tritonUrl, onProgress, signal }) {
  const cropShape = crop.stop.map((s, k) => s - crop.start[k]);
  const perm = modelAxes(img);
  const tiles = makeTiles(crop, level.shape3);
  const nChannels = model.kind === "affinities" ? model.channels.length : 1;
  const out = new Uint8Array(nChannels * cropShape[0] * cropShape[1] * cropShape[2]);

  let pending = img.read(level, tiles[0].w0, tiles[0].w1);
  for (let i = 0; i < tiles.length; i++) {
    signal?.throwIfAborted();
    onProgress?.(i / tiles.length, `Segmenting tile ${i + 1} of ${tiles.length}`);
    const t = tiles[i];
    const chunk = await pending;
    if (i + 1 < tiles.length) {
      // Fetch the next tile from storage while the GPU works on this one.
      pending = img.read(level, tiles[i + 1].w0, tiles[i + 1].w1);
      pending.catch(() => {});
    }
    const { input, shape, strides } = toModelInput(chunk, t, perm);
    const res = await infer(tritonUrl, model.id, model.output, input, [1, 1, ...shape], { signal });
    stitch(model.kind, res.buffer, shape, strides, t, crop, cropShape, out);
  }
  onProgress?.(1, "Segmented all tiles");

  if (model.kind === "semantic") {
    const counts = new Float64Array(256);
    for (let i = 0; i < out.length; i++) counts[out[i]]++;
    const found = [...counts.keys()].filter((id) => id > 0 && counts[id] > 0).sort((a, b) => counts[b] - counts[a]);
    const segmentNames = Object.fromEntries(found.map((id) => [id, model.classes[id][0]]));
    return {
      data: out,
      segmentNames,
      properties: found.map((id) => ({ "label-value": id, name: model.classes[id][0] })),
      summary: `Found ${found.length} class${found.length === 1 ? "" : "es"}: ${found.slice(0, 5).map((id) => model.classes[id][0]).join(", ")}${found.length > 5 ? ` and ${found.length - 5} more` : ""}`,
    };
  }
  return { data: out, channels: nChannels, summary: `${nChannels} affinity channels; x, y, z shown as red, green, blue` };
}

/** perm[m] = array spatial axis of model axis m (the model expects x, y, z). */
function modelAxes(img) {
  const names = img.spatial.map((i) => img.axes[i].name.toLowerCase());
  return ["x", "y", "z"].every((n) => names.includes(n)) ? ["x", "y", "z"].map((n) => names.indexOf(n)) : [2, 1, 0];
}

/** Tiles whose cores cover the crop; each window = core + margin, clamped, padded to a multiple of 8. */
function makeTiles(crop, shape) {
  const perAxis = crop.start.map((start, k) => {
    const list = [];
    for (let c0 = start; c0 < crop.stop[k]; c0 += CORE) {
      const c1 = Math.min(c0 + CORE, crop.stop[k]);
      let w0 = Math.max(0, c0 - MARGIN), w1 = Math.min(shape[k], c1 + MARGIN);
      const size = Math.ceil((w1 - w0) / 8) * 8;
      let extra = size - (w1 - w0);
      const up = Math.min(extra, shape[k] - w1); w1 += up; extra -= up;
      const down = Math.min(extra, w0); w0 -= down;
      list.push({ c0, c1, w0, w1, size }); // any remaining extra is zero padding
    }
    return list;
  });
  const tiles = [];
  for (const a of perAxis[0]) for (const b of perAxis[1]) for (const c of perAxis[2]) {
    const ax = [a, b, c];
    tiles.push({
      c0: ax.map((t) => t.c0), c1: ax.map((t) => t.c1),
      w0: ax.map((t) => t.w0), w1: ax.map((t) => t.w1), size: ax.map((t) => t.size),
    });
  }
  return tiles;
}

/** Normalize and transpose a read window into the model's (X, Y, Z) layout. */
function toModelInput(chunk, tile, perm) {
  const shape = perm.map((k) => tile.size[k]);                     // model order
  const mStride = [shape[1] * shape[2], shape[2], 1];
  const strides = [0, 1, 2].map((k) => mStride[perm.indexOf(k)]);   // per array axis
  const input = new Float32Array(shape[0] * shape[1] * shape[2]);
  const { data, stride, norm } = chunk;
  const [n0, n1, n2] = chunk.shape, [s0, s1, s2] = stride, [d0, d1, d2] = strides;
  const { offset, scale } = norm;
  for (let a = 0; a < n0; a++) {
    for (let b = 0; b < n1; b++) {
      let src = a * s0 + b * s1, dst = a * d0 + b * d1;
      for (let c = 0; c < n2; c++, src += s2, dst += d2) {
        const v = (Number(data[src]) - offset) * scale;
        input[dst] = v < 0 ? 0 : v > 1 ? 1 : v;
      }
    }
  }
  return { input, shape, strides };
}

/** Copy a tile's core into the crop: class IDs, or every affinity channel as uint8 (× 255). */
function stitch(kind, buffer, shape, strides, t, crop, cropShape, out) {
  const n = shape[0] * shape[1] * shape[2];
  const cropN = cropShape[0] * cropShape[1] * cropShape[2];
  const labels = kind === "semantic" ? new Uint8Array(buffer) : null;
  const aff = kind === "semantic" ? null : new Uint16Array(buffer); // fp16 bits, (C, X, Y, Z)
  const nChannels = labels ? 1 : aff.length / n;
  const [d0, d1, d2] = strides;
  for (let a = t.c0[0]; a < t.c1[0]; a++) {
    for (let b = t.c0[1]; b < t.c1[1]; b++) {
      const src0 = (a - t.w0[0]) * d0 + (b - t.w0[1]) * d1 + (t.c0[2] - t.w0[2]) * d2;
      const dst0 = ((a - crop.start[0]) * cropShape[1] + (b - crop.start[1])) * cropShape[2] + (t.c0[2] - crop.start[2]);
      const len = t.c1[2] - t.c0[2];
      for (let ch = 0; ch < nChannels; ch++) {
        let src = src0 + ch * n, dst = dst0 + ch * cropN;
        if (labels) for (let c = 0; c < len; c++, src += d2, dst++) out[dst] = labels[src];
        else for (let c = 0; c < len; c++, src += d2, dst++) out[dst] = HALF_TO_BYTE[aff[src]];
      }
    }
  }
}

/** fp16 bit pattern -> round(value × 255), clamped to [0, 255] (affinities are sigmoid outputs). */
const HALF_TO_BYTE = (() => {
  const lut = new Uint8Array(65536);
  for (let h = 0; h < 65536; h++) {
    const exp = (h >> 10) & 31, frac = h & 1023, sign = h >> 15 ? -1 : 1;
    const v = exp === 0 ? sign * frac * 2 ** -24 : exp === 31 ? (frac ? 0 : sign * Infinity) : sign * (1 + frac / 1024) * 2 ** (exp - 15);
    lut[h] = Math.max(0, Math.min(255, Math.round(v * 255)));
  }
  return lut;
})();
