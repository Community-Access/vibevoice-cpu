"""Reference-voice management.

VibeVoice clones a voice from a short reference ``.wav``. This module downloads a
curated set of reference samples from the community repo's ``demo/voices`` folder
and exposes them by friendly names (``en-Alice_woman.wav`` -> ``Alice``), the same
simplification the upstream ``VoiceMapper`` uses. You can also point at your own
``.wav`` file path anywhere.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from vibevoice_cpu.download import voices_dir

# GitHub contents API for the community repo's demo voices directory.
_VOICES_API = "https://api.github.com/repos/vibevoice-community/VibeVoice/contents/demo/voices"


def _friendly_name(filename: str) -> str:
    """'en-Alice_woman.wav' / 'Speaker_1_Andrew.wav' -> 'Alice' / 'Andrew'."""
    stem = Path(filename).stem
    # Drop a leading language tag like 'en-' / 'zh-' / 'in-'.
    stem = re.sub(r"^[a-z]{2}-", "", stem)
    # Drop trailing descriptors (gender / bgm).
    parts = [p for p in re.split(r"[_-]", stem) if p]
    drop = {"man", "woman", "male", "female", "bgm", "speaker"}
    kept = [p for p in parts if p.lower() not in drop and not p.isdigit()]
    return (kept[-1] if kept else stem) or stem


def ensure_voices(*, force: bool = False) -> Path:
    """Download the curated reference voices into the cache; return the directory."""
    target = voices_dir()
    target.mkdir(parents=True, exist_ok=True)
    if not force and any(target.glob("*.wav")):
        return target
    request = urllib.request.Request(_VOICES_API, headers={"User-Agent": "vibevoice-cpu"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        entries = json.loads(response.read().decode("utf-8"))
    for entry in entries:
        name = entry.get("name", "")
        url = entry.get("download_url")
        if not name.lower().endswith(".wav") or not url:
            continue
        dest = target / name
        if dest.exists() and not force:
            continue
        with urllib.request.urlopen(url, timeout=120) as src:  # noqa: S310
            dest.write_bytes(src.read())
    return target


def _cached_wavs() -> list[Path]:
    target = voices_dir()
    return sorted(target.glob("*.wav")) if target.exists() else []


def list_voices(*, download: bool = False) -> list[str]:
    """Friendly voice names available locally (download the set first if asked)."""
    if download and not _cached_wavs():
        ensure_voices()
    names = sorted({_friendly_name(p.name) for p in _cached_wavs()})
    return names or ["Alice"]  # sensible default name before the first download


def voice_path(voice: str, *, download: bool = True) -> Path:
    """Resolve a voice to a reference .wav path.

    ``voice`` may be a friendly name ('Alice'), a filename, or a full path to your
    own .wav. Downloads the curated set on first use if needed.
    """
    # A direct path the caller supplied.
    candidate = Path(voice).expanduser()
    if candidate.suffix.lower() == ".wav" and candidate.exists():
        return candidate.resolve()

    wavs = _cached_wavs()
    if not wavs and download:
        ensure_voices()
        wavs = _cached_wavs()
    if not wavs:
        raise FileNotFoundError(
            "No reference voices available. Run a download first (vibevoice-cpu download)."
        )

    low = voice.strip().lower()
    # Exact friendly-name match, then filename/substring match.
    for wav in wavs:
        if _friendly_name(wav.name).lower() == low:
            return wav.resolve()
    for wav in wavs:
        if low in wav.name.lower():
            return wav.resolve()
    return wavs[0].resolve()  # fall back to the first voice
