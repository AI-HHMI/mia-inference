// Resampling between voxel grids that share their outer edge: along an axis, grid voxel g covers
// source voxels [g·f, (g+1)·f), where f = grid voxel size / source voxel size.
//   f ≥ 1 (coarser grid): the area average of the source voxels it covers (no aliasing)
//   f < 1 (finer grid):   linear interpolation at the grid voxel's centre
// Done one axis at a time on C-order Float32Arrays.

/** Source index range [start, stop) needed for grid indices [gStart, gStop) along one axis. */
export function sourceWindow(gStart, gStop, f, total) {
  return [Math.max(0, Math.floor(gStart * f) - 1), Math.min(total, Math.ceil(gStop * f) + 1)];
}

/**
 * Resample `src` (shape srcShape, covering source indices from srcStart) to the grid indices
 * [outStart, outStart + outShape). `f` per axis as above. Returns a C-order Float32Array.
 */
export function resample(src, srcShape, srcStart, outStart, outShape, f) {
  let data = src, shape = srcShape;
  for (let axis = 0; axis < 3; axis++) {
    const w = axisWeights(outStart[axis], outShape[axis], f[axis], srcStart[axis], srcShape[axis]);
    ({ data, shape } = applyAxis(data, shape, axis, w, outShape[axis]));
  }
  return data;
}

/** For each output index: which source indices (relative to the window) and with which weights. */
function axisWeights(outStart, nOut, f, srcStart, srcN) {
  const ptr = new Int32Array(nOut + 1), idx = [], wts = [];
  const lo = srcStart, hi = srcStart + srcN - 1;
  const clamp = (j) => (j < lo ? lo : j > hi ? hi : j);
  for (let i = 0; i < nOut; i++) {
    const g = outStart + i;
    const pairs = [];
    if (f >= 1) {
      const a = g * f, b = (g + 1) * f;
      for (let j = Math.floor(a); j < Math.ceil(b); j++) {
        const overlap = Math.min(b, j + 1) - Math.max(a, j);
        if (overlap > 1e-9) pairs.push([clamp(j), overlap]);
      }
    } else {
      const c = (g + 0.5) * f - 0.5, j0 = Math.floor(c), t = c - j0;
      pairs.push([clamp(j0), 1 - t], [clamp(j0 + 1), t]);
    }
    const total = pairs.reduce((s, [, w]) => s + w, 0);
    for (const [j, w] of pairs) { idx.push(j - srcStart); wts.push(w / total); }
    ptr[i + 1] = idx.length;
  }
  return { ptr, idx: Int32Array.from(idx), w: Float32Array.from(wts) };
}

function applyAxis(src, shape, axis, W, nOut) {
  const outShape = shape.slice();
  outShape[axis] = nOut;
  const out = new Float32Array(outShape[0] * outShape[1] * outShape[2]);
  const sStride = [shape[1] * shape[2], shape[2], 1];
  const oStride = [outShape[1] * outShape[2], outShape[2], 1];
  const [p, q] = [0, 1, 2].filter((a) => a !== axis);
  const sa = sStride[axis], oa = oStride[axis];
  for (let i = 0; i < outShape[p]; i++) {
    for (let j = 0; j < outShape[q]; j++) {
      const sBase = i * sStride[p] + j * sStride[q], oBase = i * oStride[p] + j * oStride[q];
      for (let o = 0; o < nOut; o++) {
        let acc = 0;
        for (let k = W.ptr[o]; k < W.ptr[o + 1]; k++) acc += W.w[k] * src[sBase + W.idx[k] * sa];
        out[oBase + o * oa] = acc;
      }
    }
  }
  return { data: out, shape: outShape };
}
