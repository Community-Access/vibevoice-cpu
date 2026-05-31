"""CPU-native VibeVoice inference (with automatic GPU acceleration when present).

Offline, file-based text-to-speech: give it text + a reference voice, get a WAV.
It auto-selects the best device — **CUDA** if you have an NVIDIA GPU, **MPS** on
Apple Silicon, otherwise **CPU** — and picks the right dtype/attention for each.
The whole point is that it *works on CPU*; a GPU just makes it faster.

Follows the community VibeVoice inference API
(``VibeVoiceForConditionalGenerationInference`` + ``VibeVoiceProcessor``).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from vibevoice_cpu.download import DEFAULT_MODEL, ensure_model
from vibevoice_cpu.system import ram_warning
from vibevoice_cpu.voices import voice_path

SAMPLE_RATE = 24000


@dataclass(frozen=True)
class Device:
    kind: str          # "cuda" | "mps" | "cpu"
    dtype: object      # a torch dtype
    attn: str          # "flash_attention_2" | "sdpa"
    accelerated: bool  # True for cuda/mps


def _select_device() -> Device:
    """Pick CUDA, then Apple MPS, then CPU — with sensible dtype/attention."""
    import torch

    if torch.cuda.is_available():
        attn = "sdpa"
        try:
            import flash_attn  # type: ignore[import-not-found]  # noqa: F401

            attn = "flash_attention_2"
        except Exception:  # noqa: BLE001
            pass
        return Device("cuda", torch.bfloat16, attn, accelerated=True)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        # MPS is finicky with bfloat16; float32 is the safe choice.
        return Device("mps", torch.float32, "sdpa", accelerated=True)
    return Device("cpu", torch.float32, "sdpa", accelerated=False)


def _default_log(message: str) -> None:
    print(message, file=sys.stderr)


def _import_vibevoice():
    """Import the model + processor classes from the community ``vibevoice`` package."""
    try:
        from vibevoice.modular.modeling_vibevoice_inference import (
            VibeVoiceForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
    except ImportError as exc:  # noqa: BLE001
        raise ImportError(
            "The 'vibevoice' package is required. Install it with "
            "`pip install vibevoice-cpu[model]` or follow the community repo "
            "(github.com/vibevoice-community/VibeVoice)."
        ) from exc
    return VibeVoiceForConditionalGenerationInference, VibeVoiceProcessor


class VibeVoiceEngine:
    """Loads a VibeVoice model on the best available device and synthesizes WAVs."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        on_log=_default_log,
        cfg_scale: float = 1.3,
        cpu_threads: int | None = None,
    ) -> None:
        self._model_name = model
        self._on_log = on_log or (lambda _m: None)
        self._cfg_scale = cfg_scale
        self._cpu_threads = cpu_threads
        self._model = None
        self._processor = None
        self.device: Device | None = None

    # -- loading -----------------------------------------------------------

    def load(self) -> None:
        if self._model is not None:
            return
        import torch

        self.device = _select_device()
        if self.device.accelerated:
            self._on_log(f"VibeVoice: using {self.device.kind.upper()} acceleration.")
        else:
            self._on_log("VibeVoice: no GPU detected — running on CPU.")
            warning = ram_warning(self._model_name)
            if warning:
                self._on_log(warning)
            if self._cpu_threads:
                torch.set_num_threads(self._cpu_threads)
            elif os.cpu_count():
                torch.set_num_threads(os.cpu_count())

        model_path = ensure_model(self._model_name)
        model_cls, processor_cls = _import_vibevoice()

        self._processor = processor_cls.from_pretrained(str(model_path))
        if self.device.kind == "cuda":
            self._model = model_cls.from_pretrained(
                str(model_path),
                torch_dtype=self.device.dtype,
                device_map="cuda",
                attn_implementation=self.device.attn,
            )
        else:
            self._model = model_cls.from_pretrained(
                str(model_path),
                torch_dtype=self.device.dtype,
                attn_implementation=self.device.attn,
            )
            if self.device.kind == "mps":
                self._model = self._model.to("mps")
        self._model.eval()

    # -- synthesis ---------------------------------------------------------

    def synthesize(self, text: str, output_path: str | Path, *, voice: str = "Alice") -> Path:
        """Generate a WAV for ``text`` in ``voice`` and write it to ``output_path``."""
        if not text or not text.strip():
            raise ValueError("Cannot synthesize empty text.")
        self.load()
        import torch

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        reference = voice_path(voice)
        # Single speaker: VibeVoice expects a "Speaker 1:" script.
        script = "Speaker 1: " + " ".join(text.split())

        inputs = self._processor(
            text=[script],
            voice_samples=[[str(reference)]],
            padding=True,
            return_tensors="pt",
        )
        if self.device and self.device.kind in ("cuda", "mps"):
            inputs = {
                k: (v.to(self.device.kind) if hasattr(v, "to") else v)
                for k, v in inputs.items()
            }

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=self._cfg_scale,
                tokenizer=self._processor.tokenizer,
                generation_config={"do_sample": False},
                verbose=False,
            )

        self._processor.save_audio(outputs.speech_outputs[0], output_path=str(out))
        return out


def synthesize(
    text: str,
    output_path: str | Path,
    *,
    voice: str = "Alice",
    model: str = DEFAULT_MODEL,
    on_log=_default_log,
) -> Path:
    """One-shot convenience: load a model and synthesize a single WAV."""
    return VibeVoiceEngine(model, on_log=on_log).synthesize(text, output_path, voice=voice)
