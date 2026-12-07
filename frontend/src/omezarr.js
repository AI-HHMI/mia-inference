// Read an OME-Zarr image (v0.4 / Zarr v2 or v0.5 / Zarr v3) over HTTP, and write a label image
// into its `labels/` group through a writer (see fileglancer.js).
import * as zarr from "zarrita";

const UNIT_NM = {
  angstrom: 0.1, picometer: 1e-3, nanometer: 1, micrometer: 1e3,
  millimeter: 1e6, centimeter: 1e7, meter: 1e9,
};

/** Open the OME-Zarr image at `url` (the folder Fileglancer's data link points to). */
export async function openImage(url) {
  url = url.replace(/\/+$/, "");
  const v3 = await fetchJSON(`${url}/zarr.json`);
  let zarrVersion, ome;
  if (v3) {
    zarrVersion = 3;
    ome = v3.attributes?.ome ?? {};
  } else {
    const attrs = await fetchJSON(`${url}/.zattrs`);
    if (!attrs) throw new Error("No OME-Zarr metadata (.zattrs or zarr.json) found in this folder.");
    zarrVersion = 2;
    ome = attrs;
  }
  const ms = ome.multiscales?.[0];
  if (!ms) throw new Error("This folder is not an OME-Zarr image (no multiscales metadata).");

  const axes = ms.axes.map((a) => (typeof a === "string" ? { name: a } : a));
  const spatial = axes
    .map((a, i) => (a.type === "space" || (!a.type && "xyz".includes(a.name)) ? i : -1))
    .filter((i) => i >= 0);
  if (spatial.length !== 3) throw new Error(`Need 3 spatial axes, found ${spatial.length}.`);

  const [gScale, gTrans] = transforms(ms.coordinateTransformations, axes.length);
  const unitNm = spatial.map((i) => UNIT_NM[axes[i].unit] ?? 1);
  const levels = ms.datasets.map((d) => {
    const [s, t] = transforms(d.coordinateTransformations, axes.length);
    const scale = s.map((v, i) => v * gScale[i]);
    const translation = t.map((v, i) => v * gScale[i] + gTrans[i]);
    return {
      path: d.path,
      scale, // all axes, in the axes' own units
      translation,
      nm: spatial.map((ax, k) => scale[ax] * unitNm[k]), // spatial voxel size in nm
    };
  });

  const root = zarr.root(new zarr.FetchStore(url));
  const open = zarrVersion === 3 ? zarr.open.v3 : zarr.open.v2;
  const omeroWindow = ome.omero?.channels?.[0]?.window;

  return {
    url, zarrVersion, omeVersion: ome.version ?? ms.version ?? (zarrVersion === 3 ? "0.5" : "0.4"),
    name: ms.name || url.split("/").pop(), axes, spatial, levels, unitNm,
    /** Open a level's array; adds `.shape3` (spatial shape) to the level. */
    async array(level) {
      if (!level.arr) {
        level.arr = await open(root.resolve(level.path), { kind: "array" });
        level.shape3 = spatial.map((i) => level.arr.shape[i]);
      }
      return level.arr;
    },
    /** Read [start, stop) of the spatial axes (array order) as float32 in [0, 1], C order. */
    async read(level, start, stop) {
      const arr = await this.array(level);
      let k = 0;
      const sel = axes.map((_, i) =>
        spatial.includes(i) ? zarr.slice(start[k], stop[k++]) : 0);
      const chunk = await zarr.get(arr, sel);
      return { ...chunk, norm: normalizer(arr.dtype, omeroWindow) };
    },
  };
}

/** Names of label images already in the image's labels/ group (read fresh through the writer). */
export async function listLabels(img, writer) {
  const meta = await writer.getJSON(img.zarrVersion === 3 ? "labels/zarr.json" : "labels/.zattrs");
  return (img.zarrVersion === 3 ? meta?.attributes?.ome?.labels : meta?.labels) ?? [];
}

/**
 * Write `data` (crop-shaped, spatial array order, C order) as the label image labels/<name>
 * with the full spatial shape and voxel size of `level`; voxels outside the crop are 0.
 */
export async function writeLabels(img, level, writer, { name, data, cropStart, cropShape, properties, segmentNames, onProgress }) {
  const v3 = img.zarrVersion === 3;
  const shape = level.shape3;
  const chunks = shape.map((s) => Math.min(128, s));
  const dtype = data instanceof Uint32Array ? "uint32" : "uint8";
  const dir = `labels/${name}`;

  for (const d of ["labels", dir, `${dir}/0`]) await writer.mkdir(d);

  // Chunks: only those touching the crop; all-zero chunks are skipped (fill_value 0).
  const lo = cropStart.map((s, k) => Math.floor(s / chunks[k]));
  const hi = cropStart.map((s, k) => Math.ceil((s + cropShape[k]) / chunks[k]));
  const jobs = [];
  for (let a = lo[0]; a < hi[0]; a++)
    for (let b = lo[1]; b < hi[1]; b++)
      for (let c = lo[2]; c < hi[2]; c++) jobs.push([a, b, c]);
  let done = 0;
  await pool(jobs, 6, async (idx) => {
    const buf = fillChunk(data, cropStart, cropShape, idx, chunks);
    if (buf) await writer.put(`${dir}/0/${idx.join(".")}`, await gzip(new Uint8Array(buf.buffer)));
    onProgress?.(++done / jobs.length);
  });

  // Metadata last, so a half-written result never shows up as a label image.
  const ax = img.spatial;
  const spatialAxes = ax.map((i) => img.axes[i]);
  const multiscale = {
    ...(v3 ? {} : { version: img.omeVersion }),
    name,
    axes: spatialAxes,
    datasets: [{
      path: "0",
      coordinateTransformations: [
        { type: "scale", scale: ax.map((i) => level.scale[i]) },
        { type: "translation", translation: ax.map((i) => level.translation[i]) },
      ],
    }],
  };
  const imageLabel = {
    ...(v3 ? {} : { version: img.omeVersion }),
    source: { image: "../../" },
    ...(properties ? { properties } : {}),
  };
  if (v3) {
    await writer.put(`${dir}/0/zarr.json`, json({
      zarr_format: 3, node_type: "array", shape, data_type: dtype,
      chunk_grid: { name: "regular", configuration: { chunk_shape: chunks } },
      chunk_key_encoding: { name: "v2", configuration: { separator: "." } },
      fill_value: 0,
      codecs: [{ name: "bytes", configuration: { endian: "little" } }, { name: "gzip", configuration: { level: 5 } }],
      dimension_names: spatialAxes.map((a) => a.name),
    }));
    await writer.put(`${dir}/zarr.json`, json({
      zarr_format: 3, node_type: "group",
      attributes: { ome: { version: img.omeVersion, multiscales: [multiscale], "image-label": imageLabel } },
    }));
  } else {
    await writer.put(`${dir}/0/.zarray`, json({
      zarr_format: 2, shape, chunks, dtype: dtype === "uint8" ? "|u1" : "<u4",
      compressor: { id: "gzip", level: 5 }, fill_value: 0, order: "C", filters: null,
      dimension_separator: ".",
    }));
    await writer.put(`${dir}/.zgroup`, json({ zarr_format: 2 }));
    await writer.put(`${dir}/.zattrs`, json({ multiscales: [multiscale], "image-label": imageLabel }));
  }

  // Segment names for Neuroglancer (precomputed segment-properties format).
  if (segmentNames) {
    const ids = Object.keys(segmentNames);
    await writer.mkdir(`${dir}/segment_properties`);
    await writer.put(`${dir}/segment_properties/info`, json({
      "@type": "neuroglancer_segment_properties",
      inline: { ids, properties: [{ id: "label", type: "label", values: ids.map((i) => segmentNames[i]) }] },
    }));
  }

  // Register the new label image in labels/.
  const names = [...new Set([...(await listLabels(img, writer)), name])];
  if (v3) {
    await writer.put("labels/zarr.json", json({
      zarr_format: 3, node_type: "group", attributes: { ome: { version: img.omeVersion, labels: names } },
    }));
  } else {
    await writer.put("labels/.zgroup", json({ zarr_format: 2 }));
    await writer.put("labels/.zattrs", json({ labels: names }));
  }
}

// --- helpers ------------------------------------------------------------------------------

function transforms(list, n) {
  let scale = Array(n).fill(1), translation = Array(n).fill(0);
  for (const t of list ?? []) {
    if (t.type === "scale" && t.scale) scale = t.scale;
    if (t.type === "translation" && t.translation) translation = t.translation;
  }
  return [scale, translation];
}

/** Map raw intensities to [0, 1]: 8-bit / 255 (as in training), else the OMERO window or dtype range. */
function normalizer(dtype, window) {
  if (dtype === "uint8") return { offset: 0, scale: 1 / 255 };
  if (window && window.end > window.start) return { offset: window.start, scale: 1 / (window.end - window.start) };
  const max = { uint16: 65535, int16: 32767, int8: 127, uint32: 4294967295 }[dtype];
  return max ? { offset: 0, scale: 1 / max } : { offset: 0, scale: 1 }; // floats: assume [0, 1]
}

/** The part of the crop inside chunk `idx`, as a full chunk-sized buffer; null if all zero. */
function fillChunk(data, cropStart, cropShape, idx, chunks) {
  const buf = new data.constructor(chunks[0] * chunks[1] * chunks[2]);
  const c0 = idx.map((i, k) => i * chunks[k]);
  const from = c0.map((c, k) => Math.max(c, cropStart[k]));
  const to = c0.map((c, k) => Math.min(c + chunks[k], cropStart[k] + cropShape[k]));
  let any = false;
  for (let a = from[0]; a < to[0]; a++) {
    for (let b = from[1]; b < to[1]; b++) {
      const src = ((a - cropStart[0]) * cropShape[1] + (b - cropStart[1])) * cropShape[2] + (from[2] - cropStart[2]);
      const dst = ((a - c0[0]) * chunks[1] + (b - c0[1])) * chunks[2] + (from[2] - c0[2]);
      const row = data.subarray(src, src + to[2] - from[2]);
      buf.set(row, dst);
      if (!any) any = row.some((v) => v !== 0);
    }
  }
  return any ? buf : null;
}

async function gzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function pool(items, n, fn) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (next < items.length) await fn(items[next++]);
  }));
}

async function fetchJSON(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) return null;
  try { return await res.json(); } catch { return null; }
}

const json = (obj) => new TextEncoder().encode(JSON.stringify(obj, null, 2));
