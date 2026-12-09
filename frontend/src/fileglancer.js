// Write results back through Fileglancer's programmatic API, as the logged-in user.
// Follows fileglancer/clients/js (docs/ProgrammaticAPI.md in the Fileglancer repo): requests carry
// the same-site session cookie, and this app's origin must be in Fileglancer's api_allowed_origins.

export class Fileglancer {
  #shares = null;

  constructor(baseUrl) {
    this.base = baseUrl.replace(/\/+$/, "");
    this.origin = new URL(this.base).origin;
  }

  /** True if the user already has a Fileglancer session (hidden iframe, no popup). */
  checkSession(timeoutMs = 8000) {
    return new Promise((resolve) => {
      const iframe = document.createElement("iframe");
      iframe.style.display = "none";
      iframe.src = this.#connectUrl(true);
      this.#waitForConnect(null, timeoutMs).then((ok) => { iframe.remove(); resolve(ok); });
      document.body.appendChild(iframe);
    });
  }

  /** Open Fileglancer's login popup. Call synchronously from a click handler. */
  login(timeoutMs = 120000) {
    const popup = window.open(this.#connectUrl(false), "fileglancer-connect", "width=520,height=640");
    if (!popup) return Promise.reject(new Error("The login popup was blocked. Allow popups for this page and try again."));
    return this.#waitForConnect(popup, timeoutMs).then((ok) => {
      if (!popup.closed) popup.close();
      if (!ok) throw new Error("Fileglancer login was not completed.");
    });
  }

  /**
   * Resolve a data link (…/files/<sharing_key>/<name>[/sub/path]) to the folder it points to.
   * Only the link's owner can look it up, which is also who may write next to it.
   */
  async resolveDataLink(dataUrl) {
    const parts = new URL(dataUrl).pathname.split("/").filter(Boolean).map(decodeURIComponent);
    const i = parts[0] === "files" ? 1 : 0;
    const key = parts[i];
    const res = await this.#fetch(`/api/proxied-path/${encodeURIComponent(key)}`);
    if (res.status === 404) throw new Error("Results can only be saved into your own folders: this data link belongs to someone else.");
    await check(res);
    const link = await res.json();
    const rest = parts.slice(i + 1).join("/");
    const prefix = decodeURIComponent(link.url_prefix ?? "");
    const sub = rest === prefix ? "" : rest.startsWith(prefix + "/") ? rest.slice(prefix.length + 1) : "";
    return { fsp: link.fsp_name, path: [link.path, sub].filter(Boolean).join("/") };
  }

  /** The absolute (Linux) path of a folder from resolveDataLink or locate. */
  async pathOf({ fsp, path }) {
    const share = (await this.#fileShares()).find((s) => s.name === fsp);
    if (!share) throw new Error(`Unknown Fileglancer file share ${fsp}.`);
    return [root(share.linux_path || share.mount_path), path].filter(Boolean).join("/");
  }

  /** The file share holding the absolute path `abs`, as { fsp, path } like resolveDataLink. */
  async locate(abs) {
    let best = null;
    for (const share of await this.#fileShares()) {
      for (const r of new Set([share.linux_path, share.mount_path].filter(Boolean).map(root))) {
        if ((abs === r || abs.startsWith(`${r}/`)) && r.length > (best?.root.length ?? -1)) best = { root: r, fsp: share.name };
      }
    }
    if (!best) throw new Error(`${abs} isn't on a file share Fileglancer knows.`);
    return { fsp: best.fsp, path: abs.slice(best.root.length + 1) };
  }

  #fileShares() {
    this.#shares ??= this.#fetch("/api/file-share-paths").then(async (res) => {
      await check(res);
      return (await res.json()).paths;
    });
    this.#shares.catch(() => { this.#shares = null; });
    return this.#shares;
  }

  /** Writer for paths relative to `folder` (from resolveDataLink or locate). */
  writer({ fsp, path }) {
    const sub = (rel) => [path, rel].filter(Boolean).join("/");
    const url = (api, rel) => `/api/${api}/${encodeURIComponent(fsp)}?subpath=${encodeURIComponent(sub(rel))}`;
    const w = {
      exists: async (rel) => {
        const res = await this.#fetch(url("files", rel));
        if (res.status === 404) return false;
        await check(res);
        return true;
      },
      /** Create `rel` and any missing parent folders. */
      mkdirs: async (rel) => {
        const parts = rel.split("/").filter(Boolean);
        for (let i = 1; i <= parts.length; i++) {
          const dir = parts.slice(0, i).join("/");
          if (!(await w.exists(dir))) await w.mkdir(dir);
        }
      },
      mkdir: async (rel) => {
        const res = await this.#fetch(url("files", rel), {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type: "directory" }),
        });
        if (res.status !== 409) await check(res); // 409: already exists
      },
      put: async (rel, bytes) => check(await this.#fetch(url("content", rel), { method: "PUT", body: bytes })),
      getJSON: async (rel) => {
        const res = await this.#fetch(url("content", rel));
        if (res.status === 404) return null;
        await check(res);
        return res.json();
      },
    };
    return w;
  }

  #fetch(path, init = {}) {
    return fetch(this.base + path, { ...init, credentials: "include", cache: "no-store" });
  }

  #connectUrl(silent) {
    const url = new URL("/connect-complete", this.base);
    url.searchParams.set("origin", window.location.origin);
    if (silent) url.searchParams.set("silent", "1");
    return url.toString();
  }

  #waitForConnect(popup, timeoutMs) {
    return new Promise((resolve) => {
      const finish = (ok) => {
        window.removeEventListener("message", onMessage);
        clearInterval(poll);
        clearTimeout(timer);
        resolve(ok);
      };
      const onMessage = (e) => {
        if (e.origin === this.origin && e.data?.type === "fileglancer:connected") finish(Boolean(e.data.authenticated));
      };
      window.addEventListener("message", onMessage);
      const timer = setTimeout(() => finish(false), timeoutMs);
      const poll = popup ? setInterval(() => popup.closed && finish(false), 400) : undefined;
    });
  }
}

const root = (path) => path.replace(/\/+$/, "");

async function check(res) {
  if (res.ok) return;
  let detail = res.statusText;
  try { const body = await res.json(); detail = body.detail ?? body.error ?? detail; } catch { /* not JSON */ }
  if (res.status === 401) throw new Error("Please log in to Fileglancer and try again.");
  if (res.status === 403) {
    const denied = String(detail).match(/Permission denied: '([^']+)'/);
    if (denied) {
      throw new Error(`You don't have write permission for ${denied[1]}. Pick a folder you own, or ask ` +
        "the folder's owner to make it group-writable.");
    }
    throw new Error(`Fileglancer refused the request (${detail}). Is ${window.location.origin} ` +
      "in Fileglancer's api_allowed_origins?");
  }
  throw new Error(`Fileglancer error ${res.status}: ${detail}`);
}
