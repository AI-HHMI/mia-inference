// Results that aren't saved yet, shown in Neuroglancer anyway: each one is written as a small
// OME-Zarr into this tab's Cache Storage, and a service worker (public/sw.js) serves it under
// results/<id>/. Needs a secure context (HTTPS or localhost).

const PREFIX = "mia-results-";
const MAX_AGE_MS = 7 * 24 * 3600e3;
const cacheName = `${PREFIX}${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

/** Register the service worker; resolves false if previews aren't possible in this browser. */
export async function startPreviews() {
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return false;
  try {
    await navigator.serviceWorker.register("sw.js");
    await navigator.serviceWorker.ready;
    if (!navigator.serviceWorker.controller) {
      await new Promise((resolve, reject) => {
        navigator.serviceWorker.addEventListener("controllerchange", resolve, { once: true });
        setTimeout(() => reject(new Error("timeout")), 5000);
      });
    }
  } catch {
    return false;
  }
  // Drop what earlier tabs left behind, and this tab's results when it closes.
  for (const name of await caches.keys()) {
    const born = Number(name.slice(PREFIX.length).split("-")[0]);
    if (name.startsWith(PREFIX) && name !== cacheName && Date.now() - born > MAX_AGE_MS) caches.delete(name);
  }
  addEventListener("pagehide", (e) => { if (!e.persisted) caches.delete(cacheName); });
  return true;
}

/** A writer (as used by writeLayer) into results/<id>/; `url` is where Neuroglancer finds it. */
export async function previewWriter(id) {
  const cache = await caches.open(cacheName);
  const url = new URL(`results/${id}`, location.href).href;
  return {
    url,
    mkdir: async () => {},
    exists: async (rel) => !!(await cache.match(`${url}/${rel}`)),
    getJSON: async (rel) => (await cache.match(`${url}/${rel}`))?.json() ?? null,
    put: (rel, bytes) => cache.put(`${url}/${rel}`, new Response(bytes, {
      headers: { "Content-Type": /(^|\/)(zarr\.json|\.z\w+|info)$/.test(rel) ? "application/json" : "application/octet-stream" },
    })),
  };
}
