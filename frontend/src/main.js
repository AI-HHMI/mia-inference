// Segment with MIA: pick a model and a crop in Neuroglancer, segment it on the Triton server,
// and save the result as a new label layer (labels/<name>) inside the opened OME-Zarr folder.
import { Fileglancer } from "./fileglancer.js";
import { MODELS } from "./models.js";
import { listLabels, openImage, writeLabels } from "./omezarr.js";
import { segment } from "./segment.js";
import { centeredBox, hasCrop, imageSource, labelLayer, loadNeuroglancer, readCrop } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const SIZES = [128, 256, 384, 512];
const SHORT = { cellmap_vitl: "organelles", affinity_vitl: "neurons" };

const dataUrl = new URLSearchParams(location.search).get("url")?.replace(/\/+$/, "");
let img, ng, fg, folder, labels = [], session = false, abort = null;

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
  labels = await listLabels(img, { getJSON: (rel) => fetch(`${dataUrl}/${rel}`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null) });
  $("dataset").textContent = img.name;
  $("dataset").title = dataUrl;

  for (const [id, m] of Object.entries(MODELS)) $("model").add(new Option(m.label, id));
  updateSizes();
  $("size").value = "256";
  $("name").value = nextName();
  $("panel").hidden = false;

  ng = await loadNeuroglancer($("ng"));
  ng.set({
    layout: "4panel",
    layers: [
      { type: "image", name: img.name, source: imageSource(img) },
      ...labels.map((n) => labelLayer(img, n, { visible: false })),
    ],
  });

  // Once the image has loaded (Neuroglancer then knows the dimensions), place a default crop.
  let scheduled = false;
  ng.onChange(() => {
    if (scheduled) return;
    scheduled = true;
    setTimeout(async () => {
      scheduled = false;
      const state = ng.get();
      if (!state.dimensions) return;
      if (!hasCrop(state)) return moveCrop();
      ng.pruneCrops();
      await showCrop();
    }, 150);
  });

  $("model").onchange = () => { updateSizes(); $("name").value = nextName(); showCrop(); };
  $("size").onchange = moveCrop;
  $("center").onclick = moveCrop;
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
  const modelId = $("model").value, model = MODELS[modelId];
  const name = $("name").value.trim();
  abort = new AbortController();
  setRunning(true);
  try {
    status("Connecting to Fileglancer…");
    await loggedIn;
    session = true;
    folder ??= await fg.resolveDataLink(dataUrl);
    const writer = fg.writer(folder);
    if (await writer.exists(`labels/${name}`)) throw new Error(`A layer named “${name}” already exists. Pick another name.`);

    const level = await currentLevel();
    const crop = readCrop(ng.get(), img, level);
    if (!crop) throw new Error("No crop selected. Click “Move to view center” or draw a box.");
    const big = crop.stop.some((s, k) => s - crop.start[k] > model.maxCrop);
    if (big) throw new Error(`The crop is too large for this model (at most ${model.maxCrop} voxels per side).`);

    const result = await segment({
      img, level, modelId, model, crop, tritonUrl, signal: abort.signal,
      onProgress: (f, msg) => progress(0.9 * f, msg),
    });
    abort.signal.throwIfAborted();
    await writeLabels(img, level, writer, {
      name, data: result.data, cropStart: crop.start, cropShape: crop.stop.map((s, k) => s - crop.start[k]),
      properties: result.properties, segmentNames: result.segmentNames,
      onProgress: (f) => progress(0.9 + 0.1 * f, "Saving to Fileglancer"),
    });

    labels.push(name);
    ng.addLayer(labelLayer(img, name, { withNames: !!result.segmentNames }));
    status(`Saved as labels/${name}. ${result.summary}.`);
    $("name").value = nextName();
  } catch (err) {
    status(abort.signal.aborted ? "Cancelled." : err.message, !abort.signal.aborted);
  } finally {
    abort = null;
    setRunning(false);
  }
}

async function currentLevel() {
  const level = MODELS[$("model").value].pickLevel(img.levels);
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
  const { maxCrop: max, secondsPerTile } = MODELS[$("model").value];
  const tooBig = size.some((s) => s > max);
  const secs = tiles * secondsPerTile;
  const eta = secs < 90 ? `${Math.max(5, Math.round(secs / 5) * 5)} s` : `${Math.round(secs / 60)} min`;
  $("cropinfo").textContent = `${size.join(" × ")} voxels at ${nm} nm · ${tiles} tile${tiles > 1 ? "s" : ""}, about ${eta}` +
    (tooBig ? ` · too large, max ${max} per side` : "");
  $("cropinfo").className = tooBig ? "error" : "muted";
}

function updateSizes() {
  const max = MODELS[$("model").value].maxCrop;
  const keep = Number($("size").value) || 256;
  $("size").replaceChildren(...SIZES.filter((s) => s <= max).map((s) => new Option(`${s}³`, s)));
  $("size").value = String(Math.min(keep, max));
}

function nextName() {
  const base = SHORT[$("model").value] ?? $("model").value;
  let i = 1;
  while (labels.includes(`${base}_${i}`)) i++;
  return `${base}_${i}`;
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
