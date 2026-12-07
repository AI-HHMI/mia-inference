// MIA AI@HHMI Model Hub: pick a model and a crop in Neuroglancer, run it on the Triton server, and
// save the result as a new layer inside the opened OME-Zarr folder: labels/<name> for class labels,
// predictions/<name> for multi-channel predictions such as affinities.
import { Fileglancer } from "./fileglancer.js";
import { getModel, MODELS } from "./models.js";
import { listLayers, openImage, writeLayer } from "./omezarr.js";
import { segment } from "./segment.js";
import { affinityLayer, centeredBox, hasCrop, imageSource, labelLayer, loadNeuroglancer, readCrop } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const SIZES = [128, 256, 384, 512];

const dataUrl = new URLSearchParams(location.search).get("url")?.replace(/\/+$/, "");
let img, ng, fg, folder, session = false, abort = null;
const existing = { labels: [], predictions: [] }; // layer names already in the folder

main().catch((err) => {
  $("dataset").textContent = err.message;
  $("dataset").className = "error";
});

async function main() {
  if (!dataUrl) {
    $("dataset").textContent = "Open a dataset from Fileglancer, or paste a data link:";
    $("open").hidden = false;
    return;
  }
  const config = await fetch("config.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  const tritonUrl = (config.tritonUrl || "").replace(/\/+$/, "");
  fg = new Fileglancer(config.fileglancerUrl || new URL(dataUrl).origin);

  img = await openImage(dataUrl);
  const reader = { getJSON: (rel) => fetch(`${dataUrl}/${rel}`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null) };
  for (const group of Object.keys(existing)) existing[group] = await listLayers(img, reader, group);
  const predictionLayers = await Promise.all(existing.predictions.map(async (n) =>
    affinityLayer(img, n, await spatialScale(reader, `predictions/${n}`), { visible: false })));
  $("dataset").textContent = img.name;
  $("dataset").title = dataUrl;

  for (const m of MODELS) $("model").add(new Option(m.name, m.id));
  showModelInfo();
  updateSizes();
  $("size").value = "256";
  $("name").value = nextName();
  $("panel").hidden = false;

  ng = await loadNeuroglancer($("ng"));
  ng.set({
    layout: "4panel",
    layers: [
      { type: "image", name: img.name, source: imageSource(img) },
      ...existing.labels.map((n) => labelLayer(img, n, { visible: false })),
      ...predictionLayers,
    ],
  });

  // Once the image has loaded (Neuroglancer then knows the dimensions), place a default crop, and
  // keep the crop text up to date. A failed read (e.g. a network hiccup while fetching the level's
  // metadata) is retried, since nothing else would trigger this again once the view is still.
  let scheduled = false;
  const update = async () => {
    scheduled = false;
    try {
      const state = ng.get();
      if (!state.dimensions) return;
      if (!hasCrop(state)) return await moveCrop();
      ng.pruneCrops();
      await showCrop();
    } catch (err) {
      $("cropinfo").textContent = `Couldn't read the image (${err.message}). Retrying…`;
      $("cropinfo").className = "error";
      scheduled = true;
      setTimeout(update, 2000);
    }
  };
  ng.onChange(() => {
    if (scheduled) return;
    scheduled = true;
    setTimeout(update, 150);
  });

  $("model").onchange = () => { updateSizes(); showModelInfo(); $("name").value = nextName(); update(); };
  $("info").onclick = () => toggleModelInfo();
  const recenter = () => moveCrop().catch((err) => status(`Couldn't move the crop: ${err.message}`, true));
  $("size").onchange = recenter;
  $("center").onclick = recenter;
  $("panel").onsubmit = (e) => {
    e.preventDefault();
    if (abort) return abort.abort();
    // The login popup must open synchronously inside the click.
    run(session ? Promise.resolve() : fg.login(), tritonUrl);
  };

  fg.checkSession().then((ok) => { session = ok; });
  checkAllowed();
}

$("open").onsubmit = (e) => {
  e.preventDefault();
  location.search = `?url=${encodeURIComponent(new FormData(e.target).get("url"))}`;
};

async function run(loggedIn, tritonUrl) {
  const model = currentModel();
  const name = $("name").value.trim();
  abort = new AbortController();
  setRunning(true);
  try {
    status("Connecting to Fileglancer…");
    await loggedIn;
    session = true;
    folder ??= await fg.resolveDataLink(dataUrl);
    const writer = fg.writer(folder);
    for (const group of Object.keys(existing)) {
      if (await writer.exists(`${group}/${name}`)) throw new Error(`A layer named “${name}” already exists. Pick another name.`);
    }

    const level = await currentLevel();
    const crop = readCrop(ng.get(), img, level);
    if (!crop) throw new Error("No crop selected. Click “Move to view center” or draw a box.");
    const big = crop.stop.some((s, k) => s - crop.start[k] > model.maxCrop);
    if (big) throw new Error(`The crop is too large for this model (at most ${model.maxCrop} voxels per side).`);

    const result = await segment({
      img, level, model, crop, tritonUrl, signal: abort.signal,
      onProgress: (f, msg) => progress(0.9 * f, msg),
    });
    abort.signal.throwIfAborted();
    const group = model.kind === "affinities" ? "predictions" : "labels";
    await writeLayer(img, level, writer, {
      group, name, data: result.data, channels: result.channels, channelNames: model.channels,
      cropStart: crop.start, cropShape: crop.stop.map((s, k) => s - crop.start[k]),
      properties: result.properties, segmentNames: result.segmentNames,
      onProgress: (f) => progress(0.9 + 0.1 * f, "Saving to Fileglancer"),
    });

    existing[group].push(name);
    const spatial = img.spatial.map((ax) => level.scale[ax]);
    ng.addLayer(group === "labels" ? labelLayer(img, name, { withNames: !!result.segmentNames }) : affinityLayer(img, name, spatial));
    status(`Saved as ${group}/${name}. ${result.summary}.`);
    $("name").value = nextName();
  } catch (err) {
    status(abort.signal.aborted ? "Cancelled." : err.message, !abort.signal.aborted);
  } finally {
    abort = null;
    setRunning(false);
  }
}

async function currentLevel() {
  const level = currentModel().pickLevel(img.levels);
  await img.array(level);
  return level;
}

async function moveCrop() {
  const state = ng?.get();
  if (!state?.dimensions) return;
  const box = centeredBox(state, img, await currentLevel(), Number($("size").value));
  if (box) ng.setCrop(...box);
}

async function showCrop() {
  const level = await currentLevel();
  const crop = readCrop(ng.get(), img, level);
  const nm = level.nm.map((v) => +v.toFixed(1)).join(" × ");
  if (!crop) {
    $("cropinfo").textContent = "No crop yet.";
    return;
  }
  const size = crop.stop.map((s, k) => s - crop.start[k]);
  const tiles = size.reduce((n, s) => n * Math.ceil(s / 192), 1);
  const { maxCrop: max, secondsPerTile } = currentModel();
  const tooBig = size.some((s) => s > max);
  const secs = tiles * secondsPerTile;
  const eta = secs < 90 ? `${Math.max(5, Math.round(secs / 5) * 5)} s` : `${Math.round(secs / 60)} min`;
  $("cropinfo").textContent = `${size.join(" × ")} voxels at ${nm} nm · ${tiles} tile${tiles > 1 ? "s" : ""}, about ${eta}` +
    (tooBig ? ` · too large, max ${max} per side` : "");
  $("cropinfo").className = tooBig ? "error" : "muted";
}

function updateSizes() {
  const max = currentModel().maxCrop;
  const keep = Number($("size").value) || 256;
  $("size").replaceChildren(...SIZES.filter((s) => s <= max).map((s) => new Option(`${s}³`, s)));
  $("size").value = String(Math.min(keep, max));
}

function nextName() {
  const base = currentModel().layerPrefix;
  let i = 1;
  const taken = new Set([...existing.labels, ...existing.predictions]);
  while (taken.has(`${base}_${i}`)) i++;
  return `${base}_${i}`;
}

/** Spatial voxel size of a saved layer, read from its OME-Zarr metadata. */
async function spatialScale(reader, dir) {
  const meta = await reader.getJSON(img.zarrVersion === 3 ? `${dir}/zarr.json` : `${dir}/.zattrs`);
  const ms = (img.zarrVersion === 3 ? meta?.attributes?.ome : meta)?.multiscales?.[0];
  const scale = ms?.datasets?.[0]?.coordinateTransformations?.find((t) => t.type === "scale")?.scale ?? [];
  return scale.slice(-3); // spatial axes come last
}

function currentModel() {
  return getModel($("model").value);
}

/** Fill the info card (description, details, Hugging Face link) for the selected model. */
function showModelInfo() {
  const m = currentModel();
  const el = (tag, props = {}, ...children) => {
    const e = Object.assign(document.createElement(tag), props);
    e.append(...children);
    return e;
  };
  const rows = { ...m.details, "Largest crop": `${m.maxCrop}³ voxels` };
  $("modelinfo").replaceChildren(
    el("h2", { textContent: m.name }),
    ...m.description.map((text) => el("p", { textContent: text })),
    el("dl", {}, ...Object.entries(rows).flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])),
    el("a", { href: `https://huggingface.co/${m.huggingface}`, target: "_blank", rel: "noopener", textContent: `${m.huggingface} on Hugging Face ↗` }),
  );
}

function toggleModelInfo() {
  const open = $("modelinfo").hidden;
  $("modelinfo").hidden = !open;
  $("info").setAttribute("aria-expanded", String(open));
}

async function checkAllowed() {
  try {
    const res = await fetch(`${fg.base}/api/auth/allowed-origins`);
    const { origins = [] } = await res.json();
    if (!origins.includes(location.origin)) {
      status(`Saving won't work yet: ask the Fileglancer admins to add ${location.origin} to api_allowed_origins.`, true);
    }
  } catch { /* older Fileglancer without this endpoint: find out on save */ }
}

function setRunning(running) {
  for (const id of ["model", "size", "center", "name"]) $(id).disabled = running;
  $("run").textContent = running ? "Cancel" : "Segment";
  $("run").classList.toggle("cancel", running);
  $("bar").hidden = !running;
  if (running) progress(0, "");
}

function progress(f, msg) {
  $("bar").value = f;
  if (msg) status(msg);
}

function status(msg, isError = false) {
  $("status").textContent = msg;
  $("status").className = isError ? "error" : "muted";
}
