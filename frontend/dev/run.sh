#!/usr/bin/env bash
# Try the "MIA AI@HHMI Model Hub" page locally, with a stand-in for Fileglancer.
#
#   frontend/dev/run.sh <OME-Zarr folder | https URL of one> [TRITON_URL]
#
# TRITON_URL defaults to the shared server, http://mia-hub.int.janelia.org:8000. Results are saved into <folder>/labels/
# (or ./mia-dev-output/<dataset>/ for a URL or a read-only folder). Open the printed link;
# Ctrl+C stops everything.
set -euo pipefail

source=${1:?usage: frontend/dev/run.sh <OME-Zarr folder or URL> [TRITON_URL]}
triton=${2:-${TRITON_URL:-http://mia-hub.int.janelia.org:8000}}
here=$(cd "$(dirname "$0")" && pwd)
engine=$(command -v docker || command -v podman)

echo "Building the frontend image (the first build takes a few minutes)…"
"$engine" build -q -f "$here/../Containerfile" -t mia-frontend:dev "$here/.." >/dev/null

# A container left over from an earlier run (e.g. a closed terminal) would block the name and port.
"$engine" rm -f mia-frontend-dev >/dev/null 2>&1 || true

python3 "$here/fileglancer_mock.py" "$source" &
mock=$!
trap 'kill $mock 2>/dev/null; "$engine" rm -f mia-frontend-dev >/dev/null 2>&1' EXIT

name=$(basename "${source%/}")
echo
echo "Open:  http://localhost:8080/?url=http%3A%2F%2Flocalhost%3A9000%2Ffiles%2FKEY%2F${name}"
echo "(On a remote machine, forward ports 8080 and 9000 first.)"
echo
"$engine" run --rm --name mia-frontend-dev -p 127.0.0.1:8080:8080 \
  -e TRITON_URL="$triton" -e FILEGLANCER_URL=http://localhost:9000 \
  mia-frontend:dev 2>&1 | grep --line-buffered -v -E '" (200|206|304|404) |docker-entrypoint|notice'
