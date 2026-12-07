"""Download weights for the models in a Triton model repository.

Each model's config.pbtxt names its Hugging Face repo (`hf_repo_id`) and the commit to use
(`hf_revision`). Files go to <weights-root>/<model name>/{config.json,model.safetensors}, next to a
REVISION file naming that commit; the server checks it on load. Models already at the pinned
commit are skipped; others are updated.

    python scripts/download_weights.py                   # all models
    python scripts/download_weights.py affinity_vitl     # just one
"""

from __future__ import annotations  # `str | None` on Python 3.9

import argparse
import re
import sys
from pathlib import Path

FILES = ("config.json", "model.safetensors")
REVISION_FILE = "REVISION"


def parameter(pbtxt: str, key: str) -> str | None:
    """The string value of `parameters: { key: "<key>" ... }` in a config.pbtxt."""
    match = re.search(
        rf'key:\s*"{key}"\s*,?\s*value:\s*\{{\s*string_value:\s*"([^"]+)"', pbtxt
    )
    return match.group(1) if match else None


def find_models(model_repository: Path) -> dict[str, tuple[str, str | None]]:
    """Map model name -> (Hugging Face repo id, pinned commit), read from each config.pbtxt."""
    models = {}
    for pbtxt in sorted(model_repository.glob("*/config.pbtxt")):
        text = pbtxt.read_text()
        repo = parameter(text, "hf_repo_id")
        if repo:
            models[pbtxt.parent.name] = (repo, parameter(text, "hf_revision"))
    return models


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="model names (default: all)")
    parser.add_argument("--model-repository", type=Path, default=repo_root / "model_repository")
    parser.add_argument("--weights-root", type=Path, default=repo_root / "weights")
    args = parser.parse_args()

    available = find_models(args.model_repository)
    selected = args.models or list(available)
    unknown = sorted(set(selected) - set(available))
    if unknown:
        print(f"Unknown model(s) {unknown}; available: {sorted(available)}", file=sys.stderr)
        return 1
    unpinned = [name for name in selected if not available[name][1]]
    if unpinned:
        print(f"No hf_revision in the config.pbtxt of {unpinned}: pin a commit first.", file=sys.stderr)
        return 1

    from huggingface_hub import hf_hub_download

    for name in selected:
        repo, revision = available[name]
        target = args.weights_root / name
        marker = target / REVISION_FILE
        present = all((target / f).is_file() for f in FILES)
        if present and marker.is_file() and marker.read_text().strip() == revision:
            print(f"{name}: {repo}@{revision[:7]} already in {target}, skipping")
            continue
        # Files already at this commit are kept (hf_hub_download compares them), others replaced.
        print(f"{name}: downloading {repo}@{revision[:7]} -> {target}")
        for f in FILES:
            hf_hub_download(repo, filename=f, revision=revision, local_dir=target)
        marker.write_text(revision + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
