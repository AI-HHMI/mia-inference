// Per-model preprocessing. Each model's `input` section in models.js says what it expects; this
// module turns that into a plan for one dataset (planPreprocessing, once) and applies the plan to
// every tile (readTile). Steps always run in this order:
//
//   channel → resolution → intensity → clamp to [0, 1] → invert
//
// (Axis order and tiling are done by segment.js.) To add a new intensity method, add an entry to
// INTENSITY_METHODS; to add a new way of handling resolution, add a case to planResolution.
import { resample, sourceWindow } from "./resample.js";

const RESOLUTION_DEFAULTS = { tolerance: 0.02, otherwise: "resample", maxAnisotropy: 3 };
const STATS_MIN_VOXELS = 2 ** 20;   // percentiles come from the coarsest level with ≥ 1 M voxels…
const STATS_MAX_VOXELS = 2 ** 24;   // …or a central block if no level is that small

/**
 * Intensity methods: each turns raw values into [0, 1] as (value − offset) × scale, and returns
 * { offset, scale, note? }. Used in models.js as e.g. { divide: 255 } or { percentiles: [0.1, 99.9] }.
 */
export const INTENSITY_METHODS = {
  /** { divide: n }: value / n, e.g. 8-bit data / 255. */
  divide: async (n) => ({ offset: 0, scale: 1 / n }),
  /** { range: [min, max] }: a fixed range mapped to [0, 1]. */
  range: async ([min, max]) => ({ offset: min, scale: 1 / (max - min), note: `Intensities ${min}–${max} mapped to 0–1.` }),
  /** { percentiles: [p0, p1] }: the dataset's own p0-th and p1-th percentiles mapped to [0, 1]. */
  percentiles: async ([p0, p1], ctx) => {
    const [lo, hi] = await datasetPercentiles(ctx, [p0, p1]);
    if (!(hi > lo)) return { offset: 0, scale: 1, warning: "The dataset has (almost) constant intensities." };
    return { offset: lo, scale: 1 / (hi - lo), note: `Intensities: ${p0}–${p1}th percentile (${fmtValue(lo)}–${fmtValue(hi)}) mapped to 0–1.` };
  },
};

/**
 * Work out how to preprocess `img` for `model`. Returns
 *   { grid, channel, intensity: { offset, scale }, invert, notes[], warnings[], error }
 * `grid` is the voxel grid the model runs on and results are saved on: an existing level, or a
 * resampled version of one (`grid.resampled`). It has the fields of a level (path, nm, scale,
 * translation, shape3) plus `source` (the level read from) and `factor` (grid / source voxel size).
 * `error` is set, instead of throwing, when the model can't run on this dataset.
 */
export async function planPreprocessing(img, model) {
  const spec = model.input;
  const plan = { channel: spec.channel ?? 0, invert: !!spec.invert, notes: [], warnings: [], error: null };
  await Promise.all(img.levels.map((l) => img.array(l))); // shape and data type of every level

  // 1. Channel
  if (img.channelAxis >= 0) {
    const n = img.levels[0].arr.shape[img.channelAxis];
    if (plan.channel >= n) return { ...plan, error: `This model reads channel ${plan.channel}, but the dataset has ${n}.` };
  }

  // 2. Resolution
  const res = planResolution(img, spec.resolution);
  if (res.error) return { ...plan, error: res.error };
  plan.grid = res.grid;
  plan.notes.push(...(res.notes ?? []));
  plan.warnings.push(...(res.warnings ?? []));

  // 3. Intensity, by the data type of the level that is read
  const dtype = plan.grid.source.arr.dtype;
  const rule = spec.intensity[dtype] ?? spec.intensity.default;
  if (!rule) return { ...plan, error: `This model has no intensity rule for ${dtype} data.` };
  const [method, value] = Object.entries(rule)[0];
  const impl = INTENSITY_METHODS[method];
  if (!impl) throw new Error(`Unknown intensity method "${method}" in models.js`);
  const result = await impl(value, { img, channel: plan.channel, dtype });
  plan.intensity = { offset: result.offset, scale: result.scale };
  if (result.note) plan.notes.push(result.note);
  if (result.warning) plan.warnings.push(result.warning);
  return plan;
}

/**
 * Read grid indices [start, stop) (spatial, array order) and apply the plan: a C-order
 * Float32Array in [0, 1] with shape stop − start.
 */
export async function readTile(img, plan, start, stop) {
  const { grid, channel, invert } = plan;
  const { offset, scale } = plan.intensity;
  const shape = stop.map((s, k) => s - start[k]);
  let data;
  if (!grid.resampled) {
    data = toFloat(await img.read(grid.source, start, stop, channel), offset, scale);
  } else {
    const win = start.map((s, k) => sourceWindow(s, stop[k], grid.factor[k], grid.source.shape3[k]));
    const raw = await img.read(grid.source, win.map((w) => w[0]), win.map((w) => w[1]), channel);
    data = resample(toFloat(raw, offset, scale), raw.shape, win.map((w) => w[0]), start, shape, grid.factor);
  }
  for (let i = 0; i < data.length; i++) {
    const v = data[i] < 0 ? 0 : data[i] > 1 ? 1 : data[i];
    data[i] = invert ? 1 - v : v;
  }
  return { data, shape };
}

// --- resolution -------------------------------------------------------------------------------

/**
 * res: { voxelNm: [8] or [2, 4, 8] (isotropic sizes, in order of preference), tolerance,
 *        otherwise: "resample" | "nearest-level" | "refuse", maxAnisotropy }
 */
function planResolution(img, res) {
  const opts = { ...RESOLUTION_DEFAULTS, ...res };
  const sizes = opts.voxelNm;
  const levels = img.levels;
  const finest = levels[0];

  const anisotropy = Math.max(...finest.nm) / Math.min(...finest.nm);
  if (anisotropy > opts.maxAnisotropy) {
    return { error: `This dataset's voxels (${fmtNm(finest.nm)} nm) are ${anisotropy.toFixed(1)}× longer along one axis; this model handles at most ${opts.maxAnisotropy}×.` };
  }

  // A level that already has one of the model's voxel sizes, in the model's order of preference.
  const matches = (l, t) => l.nm.every((v) => Math.abs(v - t) <= opts.tolerance * t);
  for (const t of sizes) {
    const level = levels.find((l) => matches(l, t));
    if (level) return { grid: levelGrid(level) };
  }

  // None: the model's size closest to the data's (geometric mean of the finest level).
  const dist = (t, nm) => Math.abs(Math.log(t / Math.cbrt(nm[0] * nm[1] * nm[2])));
  const target = sizes.reduce((best, t) => (dist(t, finest.nm) < dist(best, finest.nm) ? t : best));
  const expects = `this model expects ${listSizes(sizes)} nm isotropic voxels`;

  switch (opts.otherwise) {
    case "refuse":
      return { error: `No level of this dataset has the right voxel size: ${expects} (finest level: ${fmtNm(finest.nm)} nm).` };
    case "nearest-level": {
      const level = levels.reduce((best, l) => (dist(target, l.nm) < dist(target, best.nm) ? l : best));
      return { grid: levelGrid(level), warnings: [`Runs at ${fmtNm(level.nm)} nm; ${expects}, so results may be poor.`] };
    }
    case "resample": {
      // Read the coarsest level that is still at least as fine as the target, so data is
      // averaged down rather than interpolated up; if every level is coarser, the finest one.
      const source = levels.filter((l) => l.nm.every((v) => v <= target * (1 + opts.tolerance))).at(-1) ?? finest;
      const warnings = [`Resampled from ${fmtNm(source.nm)} nm (level ${source.path}) to ${target} nm, since ${expects}.`];
      if (source.nm.some((v) => v > 1.5 * target)) {
        warnings.push("The data is coarser than the model expects; resampling can't add detail, so results may be poor.");
      }
      return { grid: resampledGrid(img, source, target), warnings };
    }
    default:
      throw new Error(`Unknown resolution "otherwise": "${opts.otherwise}" in models.js`);
  }
}

function levelGrid(level) {
  const { path, nm, scale, translation, shape3 } = level;
  return { path, nm, scale, translation, shape3, source: level, factor: [1, 1, 1], resampled: false };
}

/**
 * An isotropic grid of `targetNm` covering the same extent as `source`. OME-Zarr translations
 * locate voxel centres, so the first grid voxel's centre moves by half the size difference.
 */
function resampledGrid(img, source, targetNm) {
  const scale = [...source.scale], translation = [...source.translation];
  const factor = source.nm.map((v) => targetNm / v);
  img.spatial.forEach((ax, k) => {
    const s = targetNm / img.unitNm[k]; // target voxel size in the axis' own unit
    translation[ax] = source.translation[ax] + (s - source.scale[ax]) / 2;
    scale[ax] = s;
  });
  const shape3 = source.shape3.map((n, k) => Math.max(1, Math.floor(n / factor[k])));
  return { path: source.path, nm: [targetNm, targetNm, targetNm], scale, translation, shape3, source, factor, resampled: true };
}

// --- intensity statistics -----------------------------------------------------------------------

/** The dataset's percentiles `ps`, from a coarse level (cached per dataset and channel). */
async function datasetPercentiles({ img, channel }, ps) {
  img.stats ??= new Map();
  const key = `${channel}:${ps.join(",")}`;
  if (!img.stats.has(key)) img.stats.set(key, computePercentiles(img, channel, ps));
  return img.stats.get(key);
}

async function computePercentiles(img, channel, ps) {
  const count = (l) => l.shape3[0] * l.shape3[1] * l.shape3[2];
  const level = img.levels.slice().reverse().find((l) => count(l) >= STATS_MIN_VOXELS) ?? img.levels[0];
  let start = [0, 0, 0], stop = level.shape3;
  if (count(level) > STATS_MAX_VOXELS) { // e.g. a single-level dataset: use a central 256³ block
    start = level.shape3.map((n) => Math.max(0, Math.floor(n / 2) - 128));
    stop = start.map((s, k) => Math.min(level.shape3[k], s + 256));
  }
  const { data } = await img.read(level, start, stop, channel);
  const small = data instanceof Uint8Array || data instanceof Int8Array || data instanceof Uint16Array || data instanceof Int16Array;
  return small ? histogramPercentiles(data, ps) : sampledPercentiles(data, ps);
}

function histogramPercentiles(data, ps) {
  const signed = data instanceof Int8Array || data instanceof Int16Array;
  const bins = data.BYTES_PER_ELEMENT === 1 ? 256 : 65536, shift = signed ? bins / 2 : 0;
  const hist = new Float64Array(bins);
  for (let i = 0; i < data.length; i++) hist[data[i] + shift]++;
  return ps.map((p) => {
    const target = (p / 100) * (data.length - 1);
    let seen = 0;
    for (let b = 0; b < bins; b++) { seen += hist[b]; if (seen > target) return b - shift; }
    return bins - 1 - shift;
  });
}

function sampledPercentiles(data, ps) {
  const step = Math.max(1, Math.ceil(data.length / 2e6));
  const sample = [];
  for (let i = 0; i < data.length; i += step) { const v = Number(data[i]); if (Number.isFinite(v)) sample.push(v); }
  const sorted = Float64Array.from(sample).sort();
  return ps.map((p) => sorted[Math.round((p / 100) * (sorted.length - 1))] ?? 0);
}

// --- helpers --------------------------------------------------------------------------------

/** zarrita chunk ({ data, shape, stride }) → C-order Float32Array of (value − offset) × scale. */
function toFloat({ data, shape, stride }, offset, scale) {
  const out = new Float32Array(shape[0] * shape[1] * shape[2]);
  const [n0, n1, n2] = shape, [s0, s1, s2] = stride;
  let o = 0;
  for (let a = 0; a < n0; a++) {
    for (let b = 0; b < n1; b++) {
      let src = a * s0 + b * s1;
      for (let c = 0; c < n2; c++, src += s2) out[o++] = (Number(data[src]) - offset) * scale;
    }
  }
  return out;
}

const fmtNm = (nm) => (nm.every((v) => Math.abs(v - nm[0]) < 1e-6) ? `${+nm[0].toFixed(2)}` : nm.map((v) => +v.toFixed(2)).join(" × "));
const fmtValue = (v) => (Number.isInteger(v) ? String(v) : v.toPrecision(3));
const listSizes = (sizes) => sizes.join(", ").replace(/, ([^,]+)$/, " or $1");
