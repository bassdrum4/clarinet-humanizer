"""CLI: render only the plain reference WAV (no humanization) from a solo clarinet MIDI.

Example:
    .venv/Scripts/python scripts/render_plain.py work/blue_skip.mid --out outputs/plain
Outputs (in --out):
    <stem>_plain.wav / .mp3   written timing, constant loudness, all notes tongued
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clarinet_humanizer.audio import TARGET_LUFS, encode_mp3, normalize_to_wav, probe  # noqa: E402
from clarinet_humanizer.performance import StyleParams, plan_plain  # noqa: E402
from clarinet_humanizer.pipeline import DEFAULT_ASSETS  # noqa: E402
from clarinet_humanizer.sampler import SR, load_samples, render_performance  # noqa: E402
from clarinet_humanizer.score import load_score  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render the plain (unhumanized) reference of a solo clarinet MIDI.")
    ap.add_argument("midi", help="input MIDI file (solo clarinet line)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/plain)")
    ap.add_argument("--assets", default=None, help="VSCO clarinet sample folder")
    ap.add_argument("--stem", default=None, help="output file stem (default: input file stem)")
    ap.add_argument("--lufs", type=float, default=TARGET_LUFS, help="target integrated loudness (LUFS)")
    ap.add_argument("--no-mp3", action="store_true", help="skip MP3 encoding")
    args = ap.parse_args(argv)

    midi = Path(args.midi)
    if not midi.exists():
        print(f"error: MIDI not found: {midi}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else ROOT / "outputs" / "plain"
    out.mkdir(parents=True, exist_ok=True)
    stem = args.stem or midi.stem
    assets = Path(args.assets) if args.assets else DEFAULT_ASSETS
    if not assets.is_dir():
        raise FileNotFoundError(f"sample folder not found: {assets}. Run scripts/fetch_vsco_clarinet.py first.")

    params = StyleParams()
    score = load_score(midi)
    print(f"score: {midi}")
    print(f"  {len(score.notes)} notes, {len(score.phrases)} phrases, {score.bpm:.1f} BPM, "
          f"{score.mode} tonic {score.tonic}, program {score.program}")
    samples = load_samples(assets)
    plain_perf = plan_plain(score, params)
    plain_audio = render_performance(plain_perf, samples, reverb_wet=0.24, seed=params.seed + 17)
    plain_wav = out / f"{stem}_plain.wav"
    stats = normalize_to_wav(plain_audio, SR, plain_wav, target_lufs=args.lufs)
    print(f"  plain: {float(stats.get('input_i', 0.0)):.2f} LUFS, planned {plain_perf.duration:.3f}s -> {plain_wav}")
    if not args.no_mp3:
        mp3 = encode_mp3(plain_wav, out / f"{stem}_plain.mp3")
        info = probe(mp3)
        print(f"  mp3: {mp3} ({info.get('duration', 0):.3f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
