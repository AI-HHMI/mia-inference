// Serves results that haven't been saved yet. The page writes each result as a small OME-Zarr into
// Cache Storage under results/<id>/ (see preview.js), and Neuroglancer reads it from there like any
// other URL. Requests outside results/ go to the network untouched.

const PREFIX = new URL("results/", self.registration.scope).pathname;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin || !url.pathname.startsWith(PREFIX)) return;
  event.respondWith(
    caches.match(url.origin + url.pathname, { ignoreMethod: true })
      .then((res) => res ?? new Response("Not found", { status: 404 })),
  );
});
