#!/bin/sh
# Runs at container start (nginx image's /docker-entrypoint.d): writes the page's config.json.
#   FILEGLANCER_URL  Fileglancer server for saving results; default: the data link's own server
set -eu
printf '{\n  "tritonUrl": "",\n  "fileglancerUrl": "%s"\n}\n' "${FILEGLANCER_URL:-}" > /usr/share/nginx/html/config.json
