"""Download weights for the models in a Triton model repository.

Each model's config.pbtxt names its Hugging Face repo in the `hf_repo_id` parameter. Files go to
<weights-root>/<model name>/{config.json,model.safetensors}; models already present are skipped.

    python scripts/download_weights.py                   # all models
    python scripts/download_weights.py affinity_vitl     # just one
"""

import argparse
import re
import sys
from pathlib import Path

FILES = ("config.json", "model.safetensors")
HF_REPO_RE = re.compile(
    r'key:\s*"hf_repo_id"\s*,?\s*value:\s*\{\s*string_value:\s*"([^"]+)"'
)


def find_models(model_repository: Path) -> dict[str, str]:
    """Map model name -> Hugging Face repo id, read from each config.pbtxt."""
    models = {}
    for pbtxt in sorted(model_repository.glob("*/config.pbtxt")):
        match = HF_REPO_RE.search(pbtxt.read_text())
        if match:
            models[pbtxt.parent.name] = match.group(1)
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

    from huggingface_hub import hf_hub_download

    for name in selected:
        target = args.weights_root / name
        if all((target / f).is_file() for f in FILES):
            print(f"{name}: already present in {target}, skipping")
            continue
        print(f"{name}: downloading {available[name]} -> {target}")
        for f in FILES:
            hf_hub_download(available[name], filename=f, local_dir=target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
