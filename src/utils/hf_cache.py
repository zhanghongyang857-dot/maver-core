"""Hugging Face cache helpers."""

from __future__ import annotations

import os
from pathlib import Path


def configure_hf_cache(root_dir: str | Path | None = None) -> dict[str, str]:
    """Set a stable project-local Hugging Face cache unless the user overrides it."""
    resolved_root = Path(
        root_dir
        or os.environ.get("PROJECT_ROOT")
        or Path(__file__).resolve().parents[2]
    ).resolve()

    hf_home = Path(os.environ.get("HF_HOME", resolved_root / ".cache" / "huggingface")).resolve()
    hf_hub_cache = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or hf_home / "hub"
    ).resolve()

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    hf_home.mkdir(parents=True, exist_ok=True)
    hf_hub_cache.mkdir(parents=True, exist_ok=True)

    return {
        "HF_HOME": os.environ["HF_HOME"],
        "HF_HUB_CACHE": os.environ["HF_HUB_CACHE"],
        "HUGGINGFACE_HUB_CACHE": os.environ["HUGGINGFACE_HUB_CACHE"],
    }
