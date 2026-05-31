"""System checks — RAM detection and a friendly "this may be slow" warning.

VibeVoice on CPU is memory-hungry: the 1.5B model in float32 is several GB of
weights plus diffusion activations. On a machine with little free RAM, generation
still works but can be very slow (or swap to disk). We surface that *before* a
long run so the caller can warn the user instead of leaving them staring at a
spinner.
"""

from __future__ import annotations

import os

# Approximate working-set needs (GB of *available* RAM) per model, float32 on CPU.
_MODEL_COMFORT_GB = {"1.5B": 16.0, "7B": 32.0}
_MODEL_MINIMUM_GB = {"1.5B": 8.0, "7B": 16.0}


def available_ram_gb() -> float | None:
    """Best-effort available (not total) RAM in GB, or None if undetectable."""
    # Prefer psutil when present (cross-platform, accurate).
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.virtual_memory().available / (1024**3)
    except Exception:  # noqa: BLE001
        pass
    # POSIX fallback (Linux/macOS): pages * page size.
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return pages * page_size / (1024**3)
    except (ValueError, OSError, AttributeError):
        pass
    return None


def ram_warning(model: str = "1.5B") -> str | None:
    """A human-readable warning if RAM looks tight for ``model``, else None.

    Generation is file-based (offline), so low RAM means "this will take a
    while," not "this is broken" — the message says exactly that.
    """
    available = available_ram_gb()
    if available is None:
        return None
    minimum = _MODEL_MINIMUM_GB.get(model, 8.0)
    comfort = _MODEL_COMFORT_GB.get(model, 16.0)
    rounded = round(available, 1)
    if available < minimum:
        return (
            f"Low memory: about {rounded} GB free, but VibeVoice {model} wants "
            f"~{minimum:.0f} GB. Generating a speech file will be very slow and may "
            "swap to disk. It will still run — just give it time."
        )
    if available < comfort:
        return (
            f"Limited memory: about {rounded} GB free (VibeVoice {model} is happiest "
            f"with ~{comfort:.0f} GB). On CPU, expect this to take a while per passage."
        )
    return None
