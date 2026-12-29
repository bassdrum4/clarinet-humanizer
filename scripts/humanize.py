"""CLI: turn a plain solo clarinet MIDI into an expressive, human-sounding performance.

Example:
    .venv/Scripts/python scripts/humanize.py work/blue_skip.mid --out outputs/blue_skip
Outputs (in --out):
    <stem>_plain.wav / .mp3        mechanical reference rendered with the same sound
    <stem>_expressive.wav / .mp3   humanized performance
    <stem>_expressive.mid          performance MIDI (timing, dynamics, pitch bend)
    <stem>_report.json             timing, dynamics and articulation details
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clarinet_humanizer.audio import TARGET_LUFS  # noqa: E402
from clarinet_humanizer.performance import StyleParams  # noqa: E402
from clarinet_humanizer.pipeline import humanize_midi  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Humanize a solo clarinet MIDI into an expressive performance.")
    ap.add_argument("midi", help="input MIDI file (solo clarinet line)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/<stem>)")
    ap.add_argument("--assets", default=None, help="VSCO clarinet sample folder")
    ap.add_argument("--stem", default=None, help="output file stem (default: input file stem)")
    ap.add_argument("--lufs", type=float, default=TARGET_LUFS, help="target integrated loudness (LUFS)")
    ap.add_argument("--seed", type=int, default=None, help="random seed for performance variation")
    ap.add_argument("--tempo-rubato", type=float, default=None, help="rubato amount 0..1.5 (default 1.15)")
    ap.add_argument("--vibrato", type=float, default=None, help="vibrato amount 0..2 (default 0.5)")
    ap.add_argument("--micro-timing", type=float, default=None, help="random onset jitter std-dev in ms (default 8.5)")
    ap.add_argument("--phrase-gap", type=float, default=None, help="extra gap inserted between phrases (beats)")
    ap.add_argument("--breaths", action="store_true", help="add synthesized breath noise in phrase gaps (default: off)")
    ap.add_argument("--no-plain", action="store_true", help="skip the plain reference render")
    ap.add_argument("--no-mp3", action="store_true", help="skip MP3 encoding")
    args = ap.parse_args(argv)

    midi = Path(args.midi)
    if not midi.exists():
        print(f"error: MIDI not found: {midi}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else ROOT / "outputs" / midi.stem
    params = StyleParams()
    if args.seed is not None:
        params.seed = args.seed
    if args.tempo_rubato is not None:
        params.tempo_rubato = args.tempo_rubato
    if args.vibrato is not None:
        params.vibrato_scale = args.vibrato
    if args.micro_timing is not None:
        params.micro_timing_ms = args.micro_timing
    if args.phrase_gap is not None:
        params.phrase_gap_beats = args.phrase_gap
    if args.breaths:
        params.breaths = True
    humanize_midi(
        midi, out, assets_dir=args.assets, params=params, target_lufs=args.lufs,
        make_plain=not args.no_plain, make_mp3=not args.no_mp3, stem=args.stem,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
