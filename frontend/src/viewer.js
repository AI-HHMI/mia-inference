// Neuroglancer in a same-origin iframe, driven through the `window.viewer` global that stock
// Neuroglancer sets (the same bridge Fileglancer's View page uses), plus the crop box.
//
// Restoring the layer list makes Neuroglancer delete and rebuild every layer, so it happens only
// at setup and when a result layer is added. Moving the crop edits the crop layer's annotations
// in place.

const CROP_LAYER = "crop";
const CROP_ID = "crop";
const BOX = 2; // AnnotationType.AXIS_ALIGNED_BOUNDING_BOX
const UNIT_M = { angstrom: 1e-10, picometer: 1e-12, nanometer: 1e-9, micrometer: 1e-6, millimeter: 1e-3, centimeter: 1e-2, meter: 1 };

/** Load Neuroglancer into `iframe` and resolve with a small handle once it is ready. */
export function loadNeuroglancer(iframe, src = "neuroglancer/") {
  return new Promise((resolve, reject) => {
    iframe.addEventListener("load", () => {
      const started = Date.now();
      const poll = setInterval(() => {
        const viewer = iframe.contentWindow?.viewer;
        if (viewer) {
          clearInterval(poll);
          resolve(handle(viewer, iframe.contentWindow));
        } else if (Date.now() - started > 30000) {
          clearInterval(poll);
          reject(new Error("Neuroglancer did not start."));
        }
      }, 200);
    }, { once: true });
    iframe.src = src;
  });
}

function handle(viewer, win) {
  const cropSource = () => viewer.layerManager.getLayerByName(CROP_LAYER)?.layer?.localAnnotations;

  // While layers are rebuilt, they briefly exist without their selection state; if the mouse is
  // over the viewer, Neuroglancer's hover update then fails ("Cannot set properties of undefined
  // (setting 'localPositionValid')"). Pausing hover tracking avoids that; the next mouse move
  // turns it back on.
  const restore = (json) => {
    viewer.mouseState.active = false;
    viewer.state.restoreState(json);
  };

  return {
    get: () => viewer.state.toJSON(),
    set: restore,
    onChange: (cb) => viewer.state.changed.add(cb),

    /** Add a layer below the crop layer. */
    addLayer(layer) {
      const state = viewer.state.toJSON();
      const others = state.layers.filter((l) => l.name !== CROP_LAYER && l.name !== layer.name);
      restore({ ...state, layers: [...others, layer, ...state.layers.filter((l) => l.name === CROP_LAYER)] });
      keepView(viewer, win, state, layer.name);
    },

    /** Move the view to `point` (global coordinates) without touching anything else. */
    setPosition: (point) => viewer.state.restoreState({ position: point }),

    /** Set the 2D panels' zoom (crossSectionScale). */
    setZoom: (scale) => viewer.state.restoreState({ crossSectionScale: scale }),

    /** Width and height in pixels of the smallest 2D panel. */
    panelSize() {
      const rects = [...win.document.querySelectorAll(".neuroglancer-rendered-data-panel")]
        .map((e) => e.getBoundingClientRect()).filter((r) => r.width > 0 && r.height > 0);
      if (!rects.length) return [win.innerWidth / 2, win.innerHeight / 2];
      return [Math.min(...rects.map((r) => r.width)), Math.min(...rects.map((r) => r.height))];
    },

    /** Call `cb` on keydown inside Neuroglancer (not while typing in one of its text fields). */
    onKey(cb) {
      win.addEventListener("keydown", (e) => { if (!isTyping(e)) cb(e); }, true);
    },

    /** Set the crop box (global coordinates); creates the crop layer the first time. */
    setCrop(pointA, pointB) {
      const src = cropSource();
      if (!src) {
        // A crop layer that is still loading: wait for it (adding another would make a "crop1",
        // and replacing it stops Neuroglancer from drawing it).
        if (viewer.layerManager.getLayerByName(CROP_LAYER)) {
          setTimeout(() => this.setCrop(pointA, pointB), 100);
          return;
        }
        const state = viewer.state.toJSON();
        restore({ ...state, layers: [...(state.layers ?? []), cropLayer(state.dimensions, pointA, pointB)] });
        return;
      }
      const box = { type: BOX, id: CROP_ID, pointA: Float32Array.from(pointA), pointB: Float32Array.from(pointB), description: "", relatedSegments: [], properties: [] };
      if (src.get(CROP_ID)) {
        const ref = src.getReference(CROP_ID);
        src.update(ref, { ...ref.value, pointA: box.pointA, pointB: box.pointB });
        ref.dispose();
      } else {
        src.add(box);
      }
      deleteOthers(src, CROP_ID);
    },

    /** If the user drew a new box, it becomes the crop and older boxes are removed. */
    pruneCrops() {
      const src = cropSource();
      if (!src) return;
      const boxes = [...src].filter((a) => a.type === BOX && !src.pending?.has(a.id));
      if (boxes.length > 1) deleteOthers(src, boxes.at(-1).id);
    },
  };
}

/**
 * Rebuilding the layer list gives Neuroglancer a new coordinate space; depending on when the
 * layers' sources load, it can then re-centre the view on the middle of all layers' bounds, far
 * from where the user was. Put the view back once the new layer has loaded, unless the user has
 * moved it in the meantime.
 */
function keepView(viewer, win, before, layerName) {
  const VIEW_KEYS = ["position", "crossSectionScale", "projectionScale", "crossSectionOrientation", "projectionOrientation"];
  const view = Object.fromEntries(VIEW_KEYS.filter((k) => before[k] !== undefined).map((k) => [k, before[k]]));
  viewer.state.restoreState(view);
  let touched = false;
  const onInput = () => { touched = true; };
  const events = ["pointerdown", "wheel", "keydown"];
  events.forEach((e) => win.addEventListener(e, onInput, true));
  const started = Date.now();
  const poll = setInterval(() => {
    const layer = viewer.layerManager.getLayerByName(layerName)?.layer;
    const loaded = layer && layer.dataSources.length > 0 && layer.dataSources.every((d) => d.loadState !== undefined);
    if (!loaded && Date.now() - started < 15000) return;
    clearInterval(poll);
    events.forEach((e) => win.removeEventListener(e, onInput, true));
    if (!touched) viewer.state.restoreState(view);
  }, 100);
}

function deleteOthers(src, keepId) {
  for (const a of [...src]) {
    if (a.id === keepId) continue;
    const ref = src.getReference(a.id);
    src.delete(ref);
    ref.dispose();
  }
}

function cropLayer(dimensions, pointA, pointB) {
  return {
    type: "annotation",
    name: CROP_LAYER,
    source: { url: "local://annotations", transform: { outputDimensions: dimensions } },
    tool: "annotateBoundingBox",
    annotationColor: "#ffd400",
    annotations: [{ type: "axis_aligned_bounding_box", id: CROP_ID, pointA, pointB }],
  };
}

/** Neuroglancer source URL for the image. */
export function imageSource(img) {
  return `zarr${img.zarrVersion}://${img.url}/`;
}

/** Where a layer's OME-Zarr lives: by default <image>/<group>/<name>. */
const layerUrl = (img, group, name, url) => url ?? `${img.url}/${group}/${encodeURIComponent(name)}`;

/** Segmentation layer for labels/<name>, or for the label image at `url`. */
export function labelLayer(img, name, { url, withNames = false, visible = true } = {}) {
  const base = layerUrl(img, "labels", name, url);
  const source = [`zarr${img.zarrVersion}://${base}/`];
  if (withNames) source.push(`precomputed://${base}/segment_properties`);
  return { type: "segmentation", name, source, visible };
}

// Channels 0–2 (affinities to the +1 neighbour along x, y, z) as red, green, blue.
const AFFINITY_SHADER = `void main() {
  emitRGB(vec3(toNormalized(getDataValue(0)), toNormalized(getDataValue(1)), toNormalized(getDataValue(2))));
}`;

/**
 * Image layer for predictions/<name>, or the prediction image at `url` (channel axis first). The channel axis is renamed to "c^",
 * Neuroglancer's channel dimension, so the shader can read several channels per voxel; that
 * transform must list every axis, hence `scale` (the layer's spatial voxel size, axis units).
 */
export function affinityLayer(img, name, scale, { url: at, visible = true } = {}) {
  const outputDimensions = { "c^": [1, ""] };
  img.spatial.forEach((ax, k) => {
    const { name: axis, unit } = img.axes[ax];
    outputDimensions[axis] = UNIT_M[unit] ? [scale[k] * UNIT_M[unit], "m"] : [scale[k], ""];
  });
  const url = `zarr${img.zarrVersion}://${layerUrl(img, "predictions", name, at)}/`;
  return { type: "image", name, source: { url, transform: { outputDimensions } }, shader: AFFINITY_SHADER, opacity: 1, visible };
}

/** The crop box from the state, in voxels of `level` (spatial array order); null if none. */
export function readCrop(state, img, level) {
  const box = cropAnnotations(state).at(-1);
  if (!box || !state.dimensions) return null;
  const a = toVoxels(state, img, level, box.pointA);
  const b = toVoxels(state, img, level, box.pointB);
  if (!a || !b) return null;
  // Neuroglancer stores points as float32: allow a little rounding error before floor/ceil.
  const start = a.map((v, k) => Math.max(0, Math.floor(Math.min(v, b[k]) + 0.01)));
  const stop = a.map((v, k) => Math.min(level.shape3[k], Math.ceil(Math.max(v, b[k]) - 0.01)));
  return stop.every((s, k) => s > start[k]) ? { start, stop } : null;
}

/** Global coordinates of the centre of `level` (e.g. the image's finest level). */
export function levelCenter(state, img, level) {
  return toGlobal(state, img, level, level.shape3.map((n) => n / 2));
}

/** Corners (global coordinates) of a `size`³ box (voxels of `level`) around the view center. */
export function centeredBox(state, img, level, size) {
  const center = toVoxels(state, img, level, state.position);
  if (!center) return null;
  const start = center.map((c, k) => {
    const s = Math.min(size, level.shape3[k]);
    return Math.max(0, Math.min(level.shape3[k] - s, Math.round(c - s / 2)));
  });
  const stop = start.map((s, k) => s + Math.min(size, level.shape3[k]));
  return [toGlobal(state, img, level, start), toGlobal(state, img, level, stop)];
}

/**
 * Whether the crop box shows in any 2D panel of a `panelSize` [w, h] px view, and where to look
 * otherwise: the box center and a zoom (crossSectionScale) that fits it, or null if it fits as is.
 * Assumes Neuroglancer's usual axis-aligned panels, each slicing across one of the first three
 * dimensions.
 */
export function cropView(state, panelSize) {
  const box = cropAnnotations(state).at(-1);
  if (!box || !state.dimensions || !state.position) return null;
  const scales = Object.values(state.dimensions).slice(0, 3).map(([s]) => s);
  const lo = [0, 1, 2].map((k) => Math.min(box.pointA[k], box.pointB[k]));
  const hi = [0, 1, 2].map((k) => Math.max(box.pointA[k], box.pointB[k]));
  const pos = state.position;
  // Half the visible extent along each dimension, in its own units (the zoom is in units of the
  // finest dimension per pixel).
  const unit = Math.min(...scales);
  const zoom = state.crossSectionScale ?? 1;
  const half = scales.map((s) => (zoom * unit * Math.min(...panelSize)) / 2 / s);
  const across = (k) => pos[k] >= lo[k] && pos[k] <= hi[k];
  const overlaps = (k) => hi[k] >= pos[k] - half[k] && lo[k] <= pos[k] + half[k];
  const visible = [0, 1, 2].some((n) => across(n) && [0, 1, 2].every((k) => k === n || overlaps(k)));
  const extent = Math.max(...[0, 1, 2].map((k) => (hi[k] - lo[k]) * scales[k])) / unit;
  const fit = extent * 1.1 / Math.min(...panelSize);
  return {
    visible,
    center: pos.map((p, k) => (k < 3 ? (lo[k] + hi[k]) / 2 : p)),
    zoom: fit > zoom ? fit : null,
  };
}

export function hasCrop(state) {
  return cropAnnotations(state).length > 0;
}

// --- helpers ------------------------------------------------------------------------------

const isTyping = (e) => e.target.closest?.("input, textarea, select, [contenteditable]");

function cropAnnotations(state) {
  const layer = state.layers?.find((l) => l.name === CROP_LAYER);
  return (layer?.annotations ?? []).filter((a) => a.type === "axis_aligned_bounding_box");
}

/** Per spatial axis k: index into the Neuroglancer dimensions and global-units -> axis-units factor. */
function axisMap(state, img) {
  const dimNames = Object.keys(state.dimensions ?? {});
  return img.spatial.map((ax) => {
    const { name, unit } = img.axes[ax];
    const j = dimNames.indexOf(name);
    if (j < 0) return null;
    const [scale, ngUnit] = state.dimensions[name];
    const factor = ngUnit === "m" && UNIT_M[unit] ? scale / UNIT_M[unit] : scale;
    return { j, factor, ax };
  });
}

function toVoxels(state, img, level, point) {
  const map = axisMap(state, img);
  if (!point || map.some((m) => !m)) return null;
  return map.map(({ j, factor, ax }) => (point[j] * factor - level.translation[ax]) / level.scale[ax]);
}

function toGlobal(state, img, level, voxels) {
  const point = [...state.position];
  axisMap(state, img).forEach(({ j, factor, ax }, k) => {
    point[j] = (voxels[k] * level.scale[ax] + level.translation[ax]) / factor;
  });
  return point;
}
