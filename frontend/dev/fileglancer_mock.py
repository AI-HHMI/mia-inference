"""Stand-in for the Fileglancer endpoints the MIA page uses, for trying the frontend locally.

    python3 fileglancer_mock.py <OME-Zarr folder | https URL of one>

Serves the image as the data link http://localhost:9000/files/KEY/<name>, inside a single file share
"local": the image's parent folder, or ./mia-dev-output/<dataset>/ for a URL or a folder you can't
write to (the image is then served from there, with results on top). Saves can go anywhere in that
share, like Fileglancer would. Listens on 127.0.0.1 only; no login.
MOCK_LOG=1 logs every request.
"""
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

SOURCE = sys.argv[1].rstrip("/")
REMOTE = SOURCE.startswith(("http://", "https://"))
NAME = os.path.basename(urlparse(SOURCE).path if REMOTE else os.path.abspath(SOURCE)) or "image"
# Writes go into the image folder itself, or into an overlay folder served on top of it.
OVERLAY = REMOTE or not os.access(SOURCE, os.W_OK)
# Folder that holds <NAME>/ and receives writes (the "file share").
# One overlay folder per dataset (parent folder name + a hash of the full path), so datasets that
# share a folder name (e.g. many crop-001.zarr) don't see each other's results.
_PARENT = os.path.basename(os.path.dirname(urlparse(SOURCE).path if REMOTE else os.path.abspath(SOURCE))) or "data"
_DATASET = f"{_PARENT}-{hashlib.sha1((SOURCE if REMOTE else os.path.abspath(SOURCE)).encode()).hexdigest()[:6]}"
SHARE = os.path.abspath(os.path.join("mia-dev-output", _DATASET)) if OVERLAY else os.path.dirname(os.path.abspath(SOURCE))
ORIGINS = os.environ.get("MIA_ORIGIN", "http://localhost:8080").split(",")
PORT = int(os.environ.get("MOCK_PORT", "9000"))
LOG_ALL = os.environ.get("MOCK_LOG") == "1"  # log every request


def share_path(rel):
    path = os.path.abspath(os.path.join(SHARE, rel))
    if path != SHARE and not path.startswith(SHARE + os.sep):
        raise PermissionError(rel)
    return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if LOG_ALL:
            sys.stderr.write(f"mock fileglancer: {self.command} {unquote(self.path)} {self.headers.get('Range', '')} -> {args[1] if len(args) > 1 else ''}\n")
        elif self.command in ("POST", "PUT"):
            sys.stderr.write(f"mock fileglancer: {self.command} {unquote(self.path)}\n")

    def reply(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        origin = self.headers.get("Origin")
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
        headers = dict(headers or {})
        headers.setdefault("Content-Length", str(len(body)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin", "*"))
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Access-Control-Allow-Methods", "GET,HEAD,POST,PUT")
        self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers", "*"))
        self.end_headers()

    def send_file(self, path):
        """Serve a file, honouring a single `Range: bytes=...` header like Fileglancer does."""
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes=") and "," not in rng:
            a, _, b = rng[6:].partition("-")
            if a:
                start, end = int(a), min(int(b), size - 1) if b else size - 1
            elif b:
                start = max(0, size - int(b))
            if start >= size or start > end:
                return self.reply(416, headers={"Content-Range": f"bytes */{size}"})
            code = 206
        headers = {"Accept-Ranges": "bytes"}
        if code == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1) if self.command != "HEAD" else b""
        if self.command == "HEAD":  # headers only, but with the real length (readers use it to find shard indexes)
            headers["Content-Length"] = str(end - start + 1)
        return self.reply(code, body, "application/octet-stream", headers)

    def subpath(self):
        return share_path(parse_qs(urlparse(self.path).query).get("subpath", [""])[0])

    def read_path(self):
        """Path to read for ?subpath=: the written copy if any, else the original image file."""
        f = self.subpath()
        image = os.path.join(SHARE, NAME)
        if OVERLAY and not REMOTE and not os.path.exists(f) and (f == image or f.startswith(image + os.sep)):
            original = os.path.join(SOURCE, os.path.relpath(f, os.path.join(SHARE, NAME)))
            if os.path.exists(original):
                return original
        return f

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        p = url.path
        try:
            if p == "/api/auth/allowed-origins":
                return self.reply(200, {"origins": ORIGINS})
            if p == "/connect-complete":
                origin = json.dumps(parse_qs(url.query)["origin"][0])
                return self.reply(200, f"""<script>
                  (window.opener || window.parent).postMessage(
                    {{type: "fileglancer:connected", authenticated: true, username: "local"}}, {origin});
                  if (window.opener) window.close();
                </script>""".encode(), "text/html")
            if p == "/api/file-share-paths":
                return self.reply(200, {"paths": [{"name": "local", "zone": "local", "mount_path": SHARE, "linux_path": SHARE}]})
            if p.startswith("/api/proxied-path/"):
                return self.reply(200, {"fsp_name": "local", "path": NAME, "url_prefix": NAME, "sharing_key": "KEY"})
            if p.startswith("/api/files/"):
                return self.reply(200, {"files": []}) if os.path.exists(self.read_path()) else self.reply(404, {"error": "Not found"})
            if p.startswith("/api/content/"):
                f = self.read_path()
                return self.send_file(f) if os.path.isfile(f) else self.reply(404, {"detail": "Not found"})
            prefix = f"/files/KEY/{NAME}"
            if p == prefix or p.startswith(prefix + "/"):
                rest = unquote(p[len(prefix):]).lstrip("/")
                f = share_path(os.path.join(NAME, rest))
                if os.path.isfile(f):
                    return self.send_file(f)
                if OVERLAY and not REMOTE and os.path.isfile(os.path.join(SOURCE, rest)):
                    return self.send_file(os.path.join(SOURCE, rest))
                if REMOTE:
                    req = urllib.request.Request(f"{SOURCE}/{rest}", method=self.command)
                    if self.headers.get("Range"):
                        req.add_header("Range", self.headers["Range"])
                    try:
                        with urllib.request.urlopen(req, timeout=60) as r:
                            keep = {k: r.headers[k] for k in ("Content-Range", "Accept-Ranges") if r.headers.get(k)}
                            return self.reply(r.status, r.read(), "application/octet-stream", keep)
                    except urllib.error.HTTPError as e:
                        return self.reply(e.code)
                return self.reply(404)
            return self.reply(404, {"detail": "Not found"})
        except PermissionError:
            return self.reply(403, {"detail": "Outside the file share"})

    def do_POST(self):
        try:
            f = self.subpath()
        except PermissionError:
            return self.reply(403, {"detail": "Outside the file share"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if body.get("type") != "directory":
            return self.reply(400, {"detail": "Invalid file type"})
        if os.path.exists(f):
            return self.reply(409, {"detail": "A file or directory with this name already exists"})
        try:
            os.makedirs(f) if OVERLAY else os.mkdir(f)
        except OSError as e:
            return self.reply(403, {"detail": str(e)})
        return self.reply(201, {"message": "Item created"})

    def do_PUT(self):
        try:
            f = self.subpath()
        except PermissionError:
            return self.reply(403, {"detail": "Outside the file share"})
        if not os.path.isdir(os.path.dirname(f)):
            return self.reply(404, {"detail": "Parent directory does not exist"})
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            with open(f, "wb") as out:
                out.write(data)
        except OSError as e:
            return self.reply(403, {"detail": str(e)})
        return self.reply(200, {"bytes_written": len(data)})


if __name__ == "__main__":
    if not REMOTE and not os.path.isdir(SOURCE):
        sys.exit(f"Not a folder: {SOURCE}")
    if OVERLAY:
        os.makedirs(os.path.join(SHARE, NAME), exist_ok=True)
    print(f"mock fileglancer: serving {SOURCE} as http://localhost:{PORT}/files/KEY/{NAME}", flush=True)
    print(f"mock fileglancer: the image is at {os.path.join(SHARE, NAME)}; saves can go anywhere in {SHARE}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
