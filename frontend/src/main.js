// MIA Model Hub: pick a model and a crop in Neuroglancer and run it on the Triton server. The result
// shows up as a layer right away, held in the browser (see preview.js); Save then writes it through
// Fileglancer, by default into the opened OME-Zarr folder (labels/<name> for class labels,
// predictions/<name> for multi-channel predictions such as affinities), or to any other folder.
import { Fileglancer } from "./fileglancer.js";
import { getModel, MODELS } from "./models.js";
import { layerScale, listLayers, openImage, writeLayer } from "./omezarr.js";
import { planPreprocessing } from "./preprocess.js";
import { previewWriter, startPreviews } from "./preview.js";
import { makeTiles, segment } from "./segment.js";
import { affinityLayer, centeredBox, cropView, hasCrop, imageSource, labelLayer, levelCenter, loadNeuroglancer, readCrop } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const SIZES = [128, 256, 384, 512];
const GROUPS = ["labels", "predictions"];

// Also accepts Neuroglancer source URLs, as Fileglancer copies them for Neuroglancer:
// "…/raw/|zarr2:" or "zarr2://…".
const dataUrl = new URLSearchParams(location.search).get("url")
  ?.replace(/\|.*$/, "").replace(/^zarr[23]?:\/\//, "").replace(/\/+$/, "");
let img, ng, fg, session = false, abort = null, previews = false;
let imagePath;           // the image folder's path on disk, once known (see imageFolder)
const taken = new Set(); // layer names in use: in the dataset (labels/ and predictions/) or unsaved
const runs = [];         // results of this session, saved or not
const plans = new Map();   // model id → preprocessing plan for this dataset (see preprocess.js)
let estimate = 0;      // expected seconds for the current crop, shown before the first tile is done

main().catch((err) => {
  $("dataset").textContent = err.message;
  $("dataset").className = "error";
});

async function main() {
  if (!dataUrl) {
    $("dataset").textContent = "Paste the Fileglancer data link of an OME-Zarr image:";
    $("open").hidden = false;
    return;
  }
  const config = await fetch("config.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  const tritonUrl = (config.tritonUrl || "").replace(/\/+$/, "");
  fg = new Fileglancer(config.fileglancerUrl || new URL(dataUrl).origin);

  img = await openImage(dataUrl);
  const reader = { getJSON: (rel) => fetch(`${dataUrl}/${rel}`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null) };
  const layers = [];
  for (const group of GROUPS) {
    for (const name of await listLayers(img, reader, group)) {
      taken.add(name);
      layers.push(group === "labels"
        ? labelLayer(img, name, { visible: false })
        : affinityLayer(img, name, await layerScale(img, reader, group, name), { visible: false }));
    }
  }
  $("dataset").textContent = img.name;
  $("dataset").title = dataUrl;

  for (const m of MODELS) $("model").add(new Option(m.name, m.id));
  showModelInfo();
  updateSizes();
  $("size").value = "256";
  $("name").value = nextName();
  $("panel").hidden = false;

  previews = await startPreviews(); // before Neuroglancer starts, so its requests go through it
  ng = await loadNeuroglancer($("ng"));
  ng.set({ layout: "4panel", layers: [{ type: "image", name: img.name, source: imageSource(img) }, ...layers] });

  // Once the image has loaded (Neuroglancer then knows the dimensions), place a default crop, and
  // keep the crop text up to date. A failed read (e.g. a network hiccup while fetching the level's
  // metadata) is retried, since nothing else would trigger this again once the view is still.
  let scheduled = false, centered = false;
  const update = async () => {
    scheduled = false;
    try {
      const state = ng.get();
      if (!state.dimensions) return;
      if (!hasCrop(state)) {
        if (!centered) {
          // Start at the image's own centre. Neuroglancer's default is the centre of all layers'
          // bounds, which other label images in the folder can move off the data.
          await img.array(img.levels[0]);
          ng.setPosition(levelCenter(state, img, img.levels[0]));
          centered = true;
        }
        return await moveCrop();
      }
      ng.pruneCrops();
      showCropView();
      await showCrop();
    } catch (err) {
      $("cropinfo").textContent = `Couldn't read the image (${err.message}). Retrying…`;
      $("cropinfo").className = "error small";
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
  $("gotobox").onclick = goToCrop;
  // C moves the box to the crosshair, like the button. Neuroglancer gets the keys once it has been
  // clicked, this page otherwise.
  const onKey = (e) => {
    if (e.code === "KeyC" && !e.ctrlKey && !e.metaKey && !e.altKey && !abort) recenter();
  };
  ng.onKey(onKey);
  addEventListener("keydown", (e) => { if (!e.target.closest?.("input, select, textarea")) onKey(e); });
  $("panel").onsubmit = (e) => {
    e.preventDefault();
    if (abort) return abort.abort();
    run(tritonUrl);
  };
  addEventListener("beforeunload", (e) => { if (runs.some((r) => !r.saved)) e.preventDefault(); });

  fg.checkSession().then((ok) => { session = ok; });
  checkAllowed();
}

$("open").onsubmit = (e) => {
  e.preventDefault();
  location.search = `?url=${encodeURIComponent(new FormData(e.target).get("url"))}`;
};

async function run(tritonUrl) {
  const model = currentModel();
  const name = $("name").value.trim();
  abort = new AbortController();
  setRunning(true);
  try {
    if (taken.has(name)) throw new Error(`A layer named “${name}” already exists. Pick another name.`);
    const plan = await currentPlan();
    if (plan.error) throw new Error(plan.error);
    const grid = plan.grid;
    const crop = readCrop(ng.get(), img, grid);
    if (!crop) throw new Error("No crop selected. Click “Move to view center” or draw a box.");
    const big = crop.stop.some((s, k) => s - crop.start[k] > model.maxCrop);
    if (big) throw new Error(`The crop is too large for this model (at most ${model.maxCrop} voxels per side).`);

    const result = await segment({
      img, plan, model, crop, tritonUrl, signal: abort.signal,
      onProgress: (f, msg) => progress(0.95 * f, msg),
    });
    abort.signal.throwIfAborted();
    const group = groupFor(model);
    const r = {
      id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, name, model, group, grid,
      size: crop.stop.map((s, k) => s - crop.start[k]), saved: null,
      layer: {
        group, name, data: result.data, channels: result.channels, channelNames: model.channels,
        cropStart: crop.start, cropShape: crop.stop.map((s, k) => s - crop.start[k]),
        properties: result.properties, segmentNames: result.segmentNames,
        info: {
          model: model.id, modelName: model.name, created: new Date().toISOString(),
          level: grid.source.path, voxelNm: grid.nm, resampled: grid.resampled, crop,
        },
      },
    };
    taken.add(name);
    runs.push(r);
    if (previews) {
      const writer = await previewWriter(r.id);
      await writeLayer(img, grid, writer, { ...r.layer, standalone: true, onProgress: (f) => progress(0.95 + 0.05 * f, "Preparing the layer") });
      showLayer(r, writer.url);
      status(`Done in ${clock(elapsed())}. ${result.summary}. Not saved yet: use Save under Results.`);
    } else {
      status(`Done in ${clock(elapsed())}. ${result.summary}. This browser can't show results before they're ` +
        "saved (that needs HTTPS): use Save under Results.", true);
    }
    addRunItem(r);
    $("name").value = nextName();
  } catch (err) {
    status(abort.signal.aborted ? "Cancelled." : err.message, !abort.signal.aborted);
  } finally {
    abort = null;
    setRunning(false);
  }
}

/** Add result `r` as a Neuroglancer layer, read from `url` (its OME-Zarr) or from the image folder. */
function showLayer(r, url) {
  const spatial = img.spatial.map((ax) => r.grid.scale[ax]);
  ng.addLayer(r.group === "labels"
    ? labelLayer(img, r.name, { url, withNames: !!r.layer.segmentNames })
    : affinityLayer(img, r.name, spatial, { url }));
}

// --- results and saving ---------------------------------------------------------------------

/** List entry for result `r`: name, what it is, whether it's saved, and a Save form. */
function addRunItem(r) {
  const same = r.size.every((s) => s === r.size[0]);
  const state = el("p", { className: "small muted saved", textContent: "Not saved" });
  const path = el("input", { className: "mono", required: true, spellcheck: false, ariaLabel: "Save to folder" });
  const save = el("button", { className: "primary", textContent: "Save" });
  const cancel = el("button", { type: "button", textContent: "Cancel" });
  const note = el("p", { className: "small" });
  const form = el("form", { className: "save", hidden: true }, path, el("div", { className: "row" }, save, cancel), note);
  const open = el("button", { type: "button", className: "link", textContent: "Save…" });
  const item = el("li", {},
    el("div", { className: "run-head" }, el("span", { className: "mono", textContent: r.name }), open),
    el("p", { className: "small muted", textContent: `${r.model.name} · ${same ? `${r.size[0]}³` : r.size.join(" × ")} voxels` }),
    state, form);

  const say = (msg, isError = false) => { note.textContent = msg; note.className = `small ${isError ? "error" : "muted"}`; };
  open.onclick = async () => {
    // The login popup must open synchronously inside the click.
    const loggedIn = session ? Promise.resolve() : fg.login();
    form.hidden = false;
    open.hidden = true;
    say("Connecting to Fileglancer…");
    try {
      await loggedIn;
      session = true;
      const folder = await imageFolder();
      path.value ||= folder ? `${folder}/${r.group}/${r.name}` : "";
      say(folder ? "Saves into the image by default; any folder you can write to works too."
        : "This data link isn't yours, so the image's folder is unknown: enter a folder you can write to.");
      path.focus();
    } catch (err) {
      say(err.message, true);
    }
  };
  cancel.onclick = () => { form.hidden = true; open.hidden = false; say(""); };
  form.onsubmit = async (e) => {
    e.preventDefault();
    for (const x of [path, save, cancel]) x.disabled = true;
    try {
      const dest = await saveRun(r, path.value, (f) => say(`Saving… ${Math.round(100 * f)}%`));
      r.saved = dest;
      state.replaceChildren("Saved to ", el("span", { className: "mono", textContent: dest }));
      form.hidden = true;
      open.hidden = false;
      say("");
    } catch (err) {
      say(err.message, true);
    } finally {
      for (const x of [path, save, cancel]) x.disabled = false;
    }
  };
  $("runs").prepend(item);
  $("results").hidden = false;
}

/** The image folder's path on disk, or null if the data link isn't the user's own. */
async function imageFolder() {
  if (imagePath === undefined) {
    try {
      imagePath = await fg.pathOf(await fg.resolveDataLink(dataUrl));
    } catch (err) {
      if (!/belongs to someone else/.test(err.message)) throw err;
      imagePath = null;
    }
  }
  return imagePath;
}

/**
 * Write result `r` to the folder `target`. <image>/labels/<name> (or predictions/) adds it to the
 * image like before; anywhere else it becomes an OME-Zarr of its own. Returns the path written.
 */
async function saveRun(r, target, onProgress) {
  const dest = target.trim().replace(/\/+$/, "").replace(/\/{2,}/g, "/");
  if (!dest.startsWith("/") || dest.split("/").some((p) => p === "." || p === "..")) {
    throw new Error("Enter a full path, starting with / (without . or ..).");
  }
  const name = dest.split("/").pop();
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(name)) throw new Error("The last folder name may only use letters, digits, _ . -");
  const folder = await imageFolder();
  const inImage = folder && dest === `${folder}/${r.group}/${name}`;

  const at = await fg.locate(dest);
  const parent = at.path.split("/").slice(0, -1).join("/");
  const fsRoot = fg.writer({ fsp: at.fsp, path: "" });
  if (await fsRoot.exists(at.path)) throw new Error(`${dest} already exists. Pick another name or folder.`);
  if (inImage) {
    await writeLayer(img, r.grid, fg.writer(await fg.locate(folder)), { ...r.layer, name, onProgress });
    taken.add(name);
  } else {
    await fsRoot.mkdirs(parent);
    await writeLayer(img, r.grid, fg.writer(at), { ...r.layer, name, standalone: true, onProgress });
  }
  if (!previews && inImage && name === r.name) showLayer(r);
  return dest;
}

/** The current model's preprocessing plan for this dataset, worked out once per model. */
function currentPlan() {
  const model = currentModel();
  if (!plans.has(model.id)) {
    const plan = planPreprocessing(img, model);
    plan.catch(() => plans.delete(model.id)); // e.g. a network error: try again next time
    plans.set(model.id, plan);
  }
  return plans.get(model.id);
}

/** The grid crops are measured in: the plan's, or the finest level if the model can't run. */
async function currentGrid() {
  const plan = await currentPlan();
  return plan.grid ?? img.levels[0];
}

/** Put a box of the chosen size around the crosshair (the view center). */
async function moveCrop() {
  const state = ng?.get();
  if (!state?.dimensions) return;
  const box = centeredBox(state, img, await currentGrid(), Number($("size").value));
  if (box) ng.setCrop(...box);
}

/** "The box is out of view", when no 2D panel shows any of it. */
function showCropView() {
  const view = cropView(ng.get(), ng.panelSize());
  $("cropview").hidden = !view || view.visible;
}

/** Move the view to the box, zooming out if it doesn't fit. */
function goToCrop() {
  const view = cropView(ng.get(), ng.panelSize());
  if (!view) return;
  ng.setPosition(view.center);
  if (view.zoom) ng.setZoom(view.zoom);
}

/** Crop size in voxels, resolution, tiles and the time estimate. */
async function showCrop() {
  showPlan(await currentPlan());
  const level = await currentGrid();
  const crop = readCrop(ng.get(), img, level);
  if (!crop) {
    $("cropinfo").textContent = "No crop yet.";
    return;
  }
  const size = crop.stop.map((s, k) => s - crop.start[k]);
  const tiles = makeTiles(crop, level.shape3, currentModel().tiling).length;
  const { maxCrop: max, secondsPerTile } = currentModel();
  const tooBig = size.some((s) => s > max);
  estimate = tiles * secondsPerTile;
  const eta = estimate < 90 ? `${Math.max(5, Math.round(estimate / 5) * 5)} s` : `${Math.round(estimate / 60)} min`;
  const same = (xs) => xs.every((x) => x === xs[0]);
  const nm = level.nm.map((v) => +v.toFixed(1));
  $("cropinfo").textContent =
    `${same(size) ? `${size[0]}³` : size.join(" × ")} voxels at ${same(nm) ? nm[0] : nm.join(" × ")} nm · ` +
    `${tiles} tile${tiles > 1 ? "s" : ""}, about ${eta}` + (tooBig ? ` · too large, max ${max}³` : "");
  $("cropinfo").className = tooBig ? "error small" : "muted small";
}

/** What preprocessing will do: notes, warnings, or why the model can't run (disables Segment). */
function showPlan(plan) {
  const lines = [
    ...plan.notes.map((t) => el("p", { className: "muted", textContent: t })),
    ...plan.warnings.map((t) => el("p", { className: "warn", textContent: t })),
    ...(plan.error ? [el("p", { className: "error", textContent: plan.error })] : []),
  ];
  $("plan").replaceChildren(...lines);
  $("plan").hidden = lines.length === 0;
  if (!abort) $("run").disabled = !!plan.error;
}

function updateSizes() {
  const max = currentModel().maxCrop;
  const keep = Number($("size").value) || 256;
  $("size").replaceChildren(...SIZES.filter((s) => s <= max).map((s) => new Option(`${s}³`, s)));
  $("size").value = String(Math.min(keep, max));
}

/** Where a result belongs in the image: labels/ for class labels, predictions/ for multi-channel output. */
const groupFor = (model) => (model.kind === "affinities" ? "predictions" : "labels");

function nextName() {
  const base = currentModel().layerPrefix;
  let i = 1;
  while (taken.has(`${base}_${i}`)) i++;
  return `${base}_${i}`;
}

// --- model info ---------------------------------------------------------------------------

function currentModel() {
  return getModel($("model").value);
}

/** Fill the info card (description, details, Hugging Face link) for the selected model. */
function showModelInfo() {
  const m = currentModel();
  const rows = { ...m.details, "Largest crop": `${m.maxCrop}³ voxels` };
  $("modelinfo").replaceChildren(
    el("h3", { textContent: m.name }),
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

// --- progress -----------------------------------------------------------------------------

let started = 0, fraction = 0, ticker = null;

function setRunning(running) {
  for (const id of ["model", "size", "center", "name"]) $(id).disabled = running;
  $("run").textContent = running ? "Cancel" : "Segment";
  $("run").classList.toggle("cancel", running);
  $("progress").hidden = !running;
  clearInterval(ticker);
  if (running) {
    started = performance.now();
    status("");
    progress(0, "");
    ticker = setInterval(showTimes, 500);
  }
}

function progress(f, msg) {
  fraction = f;
  $("bar").value = f;
  if (msg) $("phase").textContent = msg;
  showTimes();
}

/**
 * "0:24 elapsed · ~0:40 left". Starts from the crop's estimate and moves to the measured pace over
 * the first 30% (the first tile also pays for connecting and the first reads, so it runs slow).
 */
function showTimes() {
  const secs = elapsed();
  const fromEstimate = Math.max(0, estimate - secs);
  const fromPace = fraction > 0 ? (secs * (1 - fraction)) / fraction : fromEstimate;
  const w = Math.min(1, fraction / 0.3);
  const left = w * fromPace + (1 - w) * fromEstimate;
  $("times").textContent = `${clock(secs)} elapsed · ~${clock(left)} left`;
}

const elapsed = () => (performance.now() - started) / 1000;
function clock(seconds) {
  const t = Math.round(seconds);
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
}

function status(msg, isError = false) {
  $("status").textContent = msg;
  $("status").className = `${isError ? "error" : "muted"} small`;
}

function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}
