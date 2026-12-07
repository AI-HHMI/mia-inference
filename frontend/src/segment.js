// Segment a crop: overlapping windows -> Triton -> stitched result (array axis order, C order).
// How windows are laid out and combined is set per model by `tiling` in models.js.
import { readTile } from "./preprocess.js";
import { infer, modelOutputs } from "./triton.js";

const EDGE_WEIGHT = 0.02; // smallest blending weight, at a window's face
const VOTE_SLOTS = 3;     // classes kept per voxel when blending class models (3 bytes each)

/**
 * crop: { start, stop } in voxels of plan.grid (see preprocess.js), spatial axes in array order.
 * Returns { data, channels?, summary, segmentNames?, properties? }:
 *   semantic:   data = class ID per voxel (uint8, crop shape)
 *   affinities: data = model.channels.length channels of affinity × 255 (uint8, channel first)
 */
export async function segment({ img, plan, model, crop, tritonUrl, onProgress, signal }) {
  let { tiling } = model;
  let note = "";
  // Class models blend the server's top-k class probabilities (model.topOutputs). Servers that
  // don't offer them yet get hard cuts instead.
  if (tiling.blend === "linear" && model.kind === "semantic") {
    const offered = await modelOutputs(tritonUrl, model.id);
    if (!model.topOutputs?.every((name) => offered.has(name))) {
      tiling = { ...tiling, blend: "none" };
      note = " Tiles were cut, not blended: this server doesn't provide class probabilities yet.";
    }
  }
  const blend = tiling.blend === "linear";
  const blendClasses = blend && model.kind === "semantic";
  const gridShape = plan.grid.shape3;
  const cropShape = crop.stop.map((s, k) => s - crop.start[k]);
  const N = cropShape[0] * cropShape[1] * cropShape[2];
  const perm = modelAxes(img);
  const tiles = makeTiles(crop, gridShape, tiling);
  const nChannels = model.kind === "affinities" ? model.channels.length : 1;
  const out = new Uint8Array(nChannels * N);

  // Blending: weighted sums in 16-bit fixed point (about half the memory of float32), scaled so
  // that the most windows overlapping any voxel can't overflow. Affinities: a sum per channel.
  // Classes: the VOTE_SLOTS classes with the largest summed probability per voxel.
  const fixed = blend ? Math.floor(65535 / maxOverlap(tiles.perAxis, crop)) : 0;
  const acc = blend && !blendClasses ? new Uint16Array(nChannels * N) : null;
  const wsum = blend && !blendClasses ? new Float32Array(N) : null;
  const votes = blendClasses
    ? { classes: Array.from({ length: VOTE_SLOTS }, () => new Uint8Array(N)), scores: Array.from({ length: VOTE_SLOTS }, () => new Uint16Array(N)) }
    : null;

  let pending = readTile(img, plan, tiles[0].w0, tiles[0].w1);
  for (let i = 0; i < tiles.length; i++) {
    signal?.throwIfAborted();
    onProgress?.(i / tiles.length, `Tile ${i + 1} of ${tiles.length}`);
    const t = tiles[i];
    const chunk = await pending;
    if (i + 1 < tiles.length) {
      // Fetch the next tile from storage while the GPU works on this one.
      pending = readTile(img, plan, tiles[i + 1].w0, tiles[i + 1].w1);
      pending.catch(() => {});
    }
    const { input, shape, strides } = toModelInput(chunk, t, perm);
    const outputs = blendClasses ? model.topOutputs : model.output;
    const res = await infer(tritonUrl, model.id, outputs, input, [1, 1, ...shape], { signal });
    if (blendClasses) accumulateClasses(res, model.topOutputs, shape, strides, t, crop, cropShape, gridShape, votes, fixed);
    else if (blend) accumulate(res.buffer, shape, strides, t, crop, cropShape, gridShape, acc, wsum, fixed);
    else stitch(model.kind, res.buffer, shape, strides, t, crop, cropShape, out);
  }
  onProgress?.(1, "Segmented all tiles");

  if (blendClasses) {
    out.set(votes.classes[0]);
  } else if (blend) {
    for (let ch = 0; ch < nChannels; ch++) {
      for (let i = 0, j = ch * N; i < N; i++, j++) {
        out[j] = wsum[i] > 0 ? Math.min(255, Math.round((acc[j] / fixed / wsum[i]) * 255)) : 0;
      }
    }
  }

  if (model.kind === "semantic") {
    const counts = new Float64Array(256);
    for (let i = 0; i < out.length; i++) counts[out[i]]++;
    const found = [...counts.keys()].filter((id) => id > 0 && counts[id] > 0).sort((a, b) => counts[b] - counts[a]);
    const segmentNames = Object.fromEntries(found.map((id) => [id, model.classes[id][0]]));
    return {
      data: out,
      segmentNames,
      properties: found.map((id) => ({ "label-value": id, name: model.classes[id][0] })),
      summary: `Found ${found.length} class${found.length === 1 ? "" : "es"}: ${found.slice(0, 5).map((id) => model.classes[id][0]).join(", ")}${found.length > 5 ? ` and ${found.length - 5} more` : ""}.${note}`.replace(/\.$/, ""),
    };
  }
  return { data: out, channels: nChannels, summary: `${nChannels} affinity channels; x, y, z shown as red, green, blue` };
}

/**
 * The windows for `crop` on a grid of `shape`, per tiling = { size, stride, blend }. Each tile:
 * w0/w1 (window read from the grid), size (model input edge, padded to a multiple of 8) and
 * c0/c1 (the part of the crop it writes). `.perAxis` holds the windows along each axis.
 */
export function makeTiles(crop, shape, tiling) {
  const perAxis = crop.start.map((c0, k) => axisWindows(c0, crop.stop[k], shape[k], tiling));
  const tiles = [];
  for (const a of perAxis[0]) for (const b of perAxis[1]) for (const c of perAxis[2]) {
    const ax = [a, b, c];
    tiles.push({
      c0: ax.map((w) => w.c0), c1: ax.map((w) => w.c1),
      w0: ax.map((w) => w.w0), w1: ax.map((w) => w.w1), size: ax.map((w) => w.size),
    });
  }
  tiles.perAxis = perAxis;
  return tiles;
}

/**
 * Windows along one axis for the crop [c0, c1) on an axis of length n. Every window is `size`
 * long (shorter only if the axis is) and lies inside the volume, so the model always sees its
 * full input size and context.
 *   blend "none":   cores of length `stride` cover the crop; each window is its core plus
 *                   (size − stride)/2 of context on both sides, moved inward at the volume's faces
 *   blend "linear": windows every `stride`, starting (size − stride)/2 before the crop and going
 *                   as far past it, so every crop voxel lies in the middle part of some window
 */
function axisWindows(c0, c1, n, { size, stride, blend }) {
  const len = Math.min(size, n);
  const margin = Math.floor((size - stride) / 2);
  const place = (start) => Math.min(Math.max(start, 0), n - len);
  const list = [];
  if (blend === "linear") {
    for (let a = c0 - margin; ; a += stride) {
      const w0 = place(a);
      if (list.at(-1)?.w0 !== w0) list.push({ w0, w1: w0 + len, c0: Math.max(c0, w0), c1: Math.min(c1, w0 + len) });
      if (a + size >= c1 + margin || w0 + len >= n) break;
    }
  } else {
    for (let a = c0; a < c1; a += stride) {
      const w0 = place(a - margin);
      list.push({ w0, w1: w0 + len, c0: a, c1: Math.min(a + stride, c1) });
    }
  }
  const padded = Math.ceil(len / 8) * 8; // zero padding only when the axis is shorter than `size`
  return list.filter((w) => w.c1 > w.c0).map((w) => ({ ...w, size: padded }));
}

/** perm[m] = array spatial axis of model axis m (the model expects x, y, z). */
function modelAxes(img) {
  const names = img.spatial.map((i) => img.axes[i].name.toLowerCase());
  return ["x", "y", "z"].every((n) => names.includes(n)) ? ["x", "y", "z"].map((n) => names.indexOf(n)) : [2, 1, 0];
}

/** Transpose a preprocessed tile into the model's (X, Y, Z) layout, zero-padded to tile.size. */
function toModelInput(tile, t, perm) {
  const shape = perm.map((k) => t.size[k]);                         // model order
  const mStride = [shape[1] * shape[2], shape[2], 1];
  const strides = [0, 1, 2].map((k) => mStride[perm.indexOf(k)]);   // per array axis
  const input = new Float32Array(shape[0] * shape[1] * shape[2]);
  const { data } = tile;
  const [n0, n1, n2] = tile.shape, [d0, d1, d2] = strides;
  let src = 0;
  for (let a = 0; a < n0; a++) {
    for (let b = 0; b < n1; b++) {
      let dst = a * d0 + b * d1;
      for (let c = 0; c < n2; c++, dst += d2) input[dst] = data[src++];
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

/** Add a tile's affinities to the crop's weighted sums (weights: linear ramps, see rampWeights). */
function accumulate(buffer, shape, strides, t, crop, cropShape, gridShape, acc, wsum, fixed) {
  const n = shape[0] * shape[1] * shape[2];
  const cropN = cropShape[0] * cropShape[1] * cropShape[2];
  const aff = new Uint16Array(buffer); // fp16 bits, (C, X, Y, Z)
  const nChannels = aff.length / n;
  const [wa, wb, wc] = [0, 1, 2].map((k) => rampWeights(t, k, gridShape[k]));
  const [d0, d1, d2] = strides;
  for (let a = t.c0[0]; a < t.c1[0]; a++) {
    for (let b = t.c0[1]; b < t.c1[1]; b++) {
      const wab = wa[a - t.c0[0]] * wb[b - t.c0[1]];
      let src = (a - t.w0[0]) * d0 + (b - t.w0[1]) * d1 + (t.c0[2] - t.w0[2]) * d2;
      let dst = ((a - crop.start[0]) * cropShape[1] + (b - crop.start[1])) * cropShape[2] + (t.c0[2] - crop.start[2]);
      for (let c = 0; c < wc.length; c++, src += d2, dst++) {
        const w = wab * wc[c];
        wsum[dst] += w;
        for (let ch = 0; ch < nChannels; ch++) acc[ch * cropN + dst] += Math.round(HALF_TO_UNIT[aff[ch * n + src]] * w * fixed);
      }
    }
  }
}

/**
 * Add a tile's top-k classes, weighted by probability × blending weight, to each voxel's votes.
 * Each voxel keeps its VOTE_SLOTS strongest classes, strongest first; another class replaces the
 * weakest if it is stronger. The winner after all tiles is in slot 0. (Compared with summing all
 * classes: the same winner for 99.7% of voxels in tests.)
 */
function accumulateClasses(res, [classesName, probsName], shape, strides, t, crop, cropShape, gridShape, votes, fixed) {
  const n = shape[0] * shape[1] * shape[2];
  const cls = new Uint8Array(res[classesName].buffer), prob = new Uint8Array(res[probsName].buffer); // (k, X, Y, Z)
  const k = cls.length / n;
  const { classes: C, scores: V } = votes;
  const last = VOTE_SLOTS - 1;
  const [wa, wb, wc] = [0, 1, 2].map((ax) => rampWeights(t, ax, gridShape[ax]));
  const [d0, d1, d2] = strides;
  const scale = fixed / 255;
  for (let a = t.c0[0]; a < t.c1[0]; a++) {
    for (let b = t.c0[1]; b < t.c1[1]; b++) {
      const wab = wa[a - t.c0[0]] * wb[b - t.c0[1]];
      let src = (a - t.w0[0]) * d0 + (b - t.w0[1]) * d1 + (t.c0[2] - t.w0[2]) * d2;
      let d = ((a - crop.start[0]) * cropShape[1] + (b - crop.start[1])) * cropShape[2] + (t.c0[2] - crop.start[2]);
      for (let x = 0; x < wc.length; x++, src += d2, d++) {
        const w = wab * wc[x] * scale;
        for (let j = 0; j < k; j++) {
          const v = Math.round(prob[j * n + src] * w);
          if (v === 0) continue;
          const c = cls[j * n + src];
          let q = 0;
          while (q < VOTE_SLOTS && V[q][d] !== 0 && C[q][d] !== c) q++;
          if (q < VOTE_SLOTS) { C[q][d] = c; V[q][d] += v; }   // this class's slot, or an empty one
          else if (v > V[last][d]) { q = last; C[q][d] = c; V[q][d] = v; } // replace the weakest
          else continue;
          for (; q > 0 && V[q][d] > V[q - 1][d]; q--) {        // keep the slots sorted
            const tc = C[q][d], tv = V[q][d];
            C[q][d] = C[q - 1][d]; V[q][d] = V[q - 1][d]; C[q - 1][d] = tc; V[q - 1][d] = tv;
          }
        }
      }
    }
  }
}

/**
 * Blending weight along axis k for the crop voxels a tile writes: rises linearly from the
 * window's faces to its centre, but stays flat on a side that touches the volume's edge (no
 * other window covers that side, so it must not be down-weighted).
 */
function rampWeights(t, k, n) {
  const L = t.w1[k] - t.w0[k], half = L / 2;
  const out = new Float32Array(t.c1[k] - t.c0[k]);
  for (let x = t.c0[k]; x < t.c1[k]; x++) {
    const i = x - t.w0[k];
    const up = t.w0[k] > 0 ? (i + 0.5) / half : 1;
    const down = t.w1[k] < n ? (L - i - 0.5) / half : 1;
    out[x - t.c0[k]] = Math.max(EDGE_WEIGHT, Math.min(1, up, down));
  }
  return out;
}

/** The most windows overlapping any crop voxel (product over the three axes). */
function maxOverlap(perAxis, crop) {
  return perAxis.reduce((prod, windows, k) => {
    const len = crop.stop[k] - crop.start[k];
    const count = new Int32Array(len + 1);
    for (const w of windows) { count[w.c0 - crop.start[k]]++; count[w.c1 - crop.start[k]]--; }
    let run = 0, max = 1;
    for (let i = 0; i < len; i++) { run += count[i]; max = Math.max(max, run); }
    return prod * max;
  }, 1);
}

/** fp16 bit pattern -> value; -> round(value × 255) clamped to [0, 255] (affinities are sigmoids). */
const HALF_TO_UNIT = (() => {
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const exp = (h >> 10) & 31, frac = h & 1023, sign = h >> 15 ? -1 : 1;
    const v = exp === 0 ? sign * frac * 2 ** -24 : exp === 31 ? (frac ? 0 : sign * Infinity) : sign * (1 + frac / 1024) * 2 ** (exp - 15);
    lut[h] = Math.max(0, Math.min(1, v));
  }
  return lut;
})();
const HALF_TO_BYTE = HALF_TO_UNIT.map((v) => Math.round(v * 255));
