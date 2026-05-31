"""vibevoice-cpu — offline VibeVoice text-to-speech file generation.

CPU-native (uses a GPU automatically when one is present), for turning text into
**audio files** — not a live read-aloud voice. Downloads the model and reference
voices on first use, and warns when RAM is tight so a long run isn't a surprise.

    from vibevoice_cpu import synthesize
    synthesize("Hello there.", "out.wav", voice="Alice")
"""

from __future__ import annotations

from vibevoice_cpu.engine import VibeVoiceEngine, synthesize
from vibevoice_cpu.system import available_ram_gb, ram_warning
from vibevoice_cpu.voices import list_voices

__version__ = "0.1.0"
__all__ = [
    "synthesize",
    "VibeVoiceEngine",
    "list_voices",
    "available_ram_gb",
    "ram_warning",
    "__version__",
]
