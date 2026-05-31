"""Model + voice asset downloading.

Models come from the community Hugging Face mirror; reference *voice* samples
come from the community repo's ``demo/voices`` folder. Everything is cached on
disk so the first run downloads and later runs are offline.
"""

from __future__ import annotations

import os
from pathlib import Path

# Community Hugging Face mirrors (Microsoft disabled the originals in Sept 2025).
MODEL_IDS = {
    "1.5B": "vibevoice/VibeVoice-1.5B",
    "7B": "vibevoice/VibeVoice-7B",
}
DEFAULT_MODEL = "1.5B"


def cache_dir() -> Path:
    """Where models and voices are stored. Override with $VIBEVOICE_CPU_HOME."""
    override = os.environ.get("VIBEVOICE_CPU_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "vibevoice-cpu"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "vibevoice-cpu"


def models_dir() -> Path:
    return cache_dir() / "models"


def voices_dir() -> Path:
    return cache_dir() / "voices"


def resolve_model(model: str) -> str:
    """Map a short name ('1.5B') to a Hugging Face repo id, or pass an id through."""
    if model in MODEL_IDS:
        return MODEL_IDS[model]
    return model  # already a repo id or local path


def ensure_model(model: str = DEFAULT_MODEL, *, revision: str | None = None) -> Path:
    """Download (if needed) the model weights and return the local directory."""
    from huggingface_hub import snapshot_download

    repo_id = resolve_model(model)
    local = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=str(models_dir()),
    )
    return Path(local)
