"""Command-line interface for offline VibeVoice file generation.

This is a *file* generator, not a live read-aloud voice:

    vibevoice-cpu download                 # pre-fetch the model + voices
    vibevoice-cpu voices                   # list available reference voices
    vibevoice-cpu synth -o out.wav -v Alice "Hello there."
    echo "Hello there." | vibevoice-cpu synth -o out.wav

It auto-uses a GPU if present, otherwise runs on CPU (and warns when RAM is tight).
"""

from __future__ import annotations

import argparse
import sys

from vibevoice_cpu.download import DEFAULT_MODEL, ensure_model


def _read_text(args) -> str:
    if args.text:
        return " ".join(args.text)
    if args.input_file:
        with open(args.input_file, encoding="utf-8") as handle:
            return handle.read()
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vibevoice-cpu",
        description="Offline VibeVoice text-to-speech file generator (CPU, GPU if available).",
    )
    sub = parser.add_subparsers(dest="command")

    p_synth = sub.add_parser("synth", help="Generate a WAV file from text.")
    p_synth.add_argument("text", nargs="*", help="Text to speak (or pass on stdin / --input-file).")
    p_synth.add_argument("-o", "--output", required=True, help="Output .wav path.")
    p_synth.add_argument("-v", "--voice", default="Alice", help="Voice name or path to a .wav.")
    p_synth.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model (1.5B, 7B, or repo id).")
    p_synth.add_argument("-i", "--input-file", help="Read text from this file.")

    p_voices = sub.add_parser("voices", help="List available reference voices.")
    p_voices.add_argument(
        "--download", action="store_true", help="Download the voice set first if missing."
    )

    p_dl = sub.add_parser("download", help="Pre-fetch the model and voices.")
    p_dl.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model (1.5B, 7B, or repo id).")

    args = parser.parse_args(argv)

    if args.command == "voices":
        from vibevoice_cpu.voices import list_voices

        for name in list_voices(download=args.download):
            print(name)
        return 0

    if args.command == "download":
        from vibevoice_cpu.voices import ensure_voices

        print(f"Downloading VibeVoice {args.model} …", file=sys.stderr)
        path = ensure_model(args.model)
        print(f"Model: {path}", file=sys.stderr)
        ensure_voices()
        print("Voices ready.", file=sys.stderr)
        return 0

    if args.command == "synth":
        from vibevoice_cpu.engine import synthesize

        text = _read_text(args)
        if not text.strip():
            print("No text provided (use args, --input-file, or stdin).", file=sys.stderr)
            return 2
        out = synthesize(text, args.output, voice=args.voice, model=args.model)
        print(str(out))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
