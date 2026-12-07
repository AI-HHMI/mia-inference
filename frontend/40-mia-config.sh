#!/bin/sh
# Runs at container start (nginx image's /docker-entrypoint.d): fills in deployment URLs.
#   MIA_PUBLIC_URL   public address of this frontend, e.g. https://mia.int.janelia.org (required
#                    for the Fileglancer button)
#   FILEGLANCER_URL  Fileglancer server for saving results; default: the data link's own server
set -eu
html=/usr/share/nginx/html

[ -n "${MIA_PUBLIC_URL:-}" ] || echo "40-mia-config: MIA_PUBLIC_URL is not set; the Fileglancer manifest will be incomplete" >&2

printf '{\n  "tritonUrl": "",\n  "fileglancerUrl": "%s"\n}\n' "${FILEGLANCER_URL:-}" > "$html/config.json"
sed "s#\${MIA_PUBLIC_URL}#${MIA_PUBLIC_URL:-}#g" /etc/mia/fileglancer-viewer.yaml > "$html/fileglancer-viewer.yaml"
