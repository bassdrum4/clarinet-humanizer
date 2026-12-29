"""Precise pitch check using harmonic FFT peaks (clarinet fundamentals can be weak)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def harmonic_cents(mono: np.ndarray, sr: int, expected_f0: float, n_fft: int = 1 << 17,
                   harmonics=(1, 2, 3, 4, 5)) -> tuple[float, float, int]:
    """Return (cents deviation, relative peak strength, harmonic used) for the strongest harmonic."""
    n = len(mono)
    if n < 512:
        return float("nan"), 0.0, 0
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(mono * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    best = None
    for k in harmonics:
        target = expected_f0 * k
        if target > sr * 0.45:
            continue
        lo = np.searchsorted(freqs, target * 0.97)
        hi = np.searchsorted(freqs, target * 1.03)
        if hi <= lo + 2:
            continue
        seg = spec[lo:hi]
        j = int(np.argmax(seg)) + lo
        if j <= 0 or j >= len(spec) - 1:
            continue
        a, b, c = np.log(spec[j - 1] + 1e-12), np.log(spec[j] + 1e-12), np.log(spec[j + 1] + 1e-12)
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        f_peak = (j + delta) * sr / n_fft
        strength = float(spec[j])
        cents = 1200.0 * np.log2(f_peak / target)
        if best is None or strength > best[1]:
            best = (cents, strength, k)
    if best is None:
        return float("nan"), 0.0, 0
    return best


def track_pitch_cents(mono: np.ndarray, sr: int, expected_f0: float, a: float, b: float,
                      frame_s: float = 0.08, hop_s: float = 0.02) -> list[float]:
    n = int(frame_s * sr)
    hop = int(hop_s * sr)
    out = []
    i = int(a * sr)
    end = int(b * sr) - n
    win = np.hanning(n)
    n_fft = 1 << 16
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    while i <= end and i + n <= len(mono):
        seg = mono[i:i + n] * win
        spec = np.abs(np.fft.rfft(seg, n=n_fft))
        # strongest harmonic in 2..4 (skip fundamental: often weak on clarinet)
        vals = []
        for k in (2, 3, 4, 1):
            target = expected_f0 * k
            lo = np.searchsorted(freqs, target * 0.975)
            hi = np.searchsorted(freqs, target * 1.025)
            j = int(np.argmax(spec[lo:hi])) + lo
            vals.append((spec[j], k, j))
        _, k, j = max(vals)
        a0, b0, c0 = np.log(spec[j - 1] + 1e-12), np.log(spec[j] + 1e-12), np.log(spec[j + 1] + 1e-12)
        den = a0 - 2 * b0 + c0
        delta = 0.5 * (a0 - c0) / den if abs(den) > 1e-12 else 0.0
        f_peak = (j + delta) * sr / n_fft
        out.append(float(1200.0 * np.log2(f_peak / (expected_f0 * k))))
        i += hop
    return out


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "blue_skip"
    rep = json.loads(next(folder.glob("*_report.json")).read_text(encoding="utf-8"))
    stem = rep["stem"]
    x, sr = sf.read(str(folder / f"{stem}_expressive.wav"), always_2d=True)
    mono = x.mean(axis=1).astype(np.float64)
    print("== expressive: steady-note tuning (harmonic FFT) ==")
    allc = []
    for pn in rep["expressive_notes"]:
        if pn["mode"] == "staccato":
            continue
        span = pn["end"] - pn["onset"]
        if span < 0.16:
            continue
        a = pn["onset"] + min(0.10, 0.25 * span)
        b = pn["onset"] + max(0.13, 0.78 * span)
        f0 = 440.0 * 2 ** ((pn["pitch"] - 69) / 12.0)
        cents, strength, k = harmonic_cents(mono[int(a * sr):int(b * sr)], sr, f0)
        allc.append(cents)
        track = []
        if span >= 0.50:
            track = track_pitch_cents(mono, sr, f0, pn["onset"] + 0.06, pn["end"] - 0.06)
        tr = f"track mean {np.mean(track):+5.1f} std {np.std(track):4.1f} range {np.percentile(track, 95) - np.percentile(track, 5):4.1f}" if track else ""
        print(f"  {pn['index']:2d} p{pn['pitch']} {pn['mode'][:4]:4s} target_dev {pn['intonation_cents']:+5.1f}c  measured {cents:+5.1f}c (h{k}) {tr}")
    print(f"median |measured - target? | measured median {np.median(allc):+.1f} cents, median abs {np.median(np.abs(allc)):.1f}, max abs {np.max(np.abs(allc)):.1f}")

    # plain reference
    if not rep.get("plain_notes"):
        print("== plain: not rendered in this folder ==")
        return
    xp, srp = sf.read(str(folder / f"{stem}_plain.wav"), always_2d=True)
    monop = xp.mean(axis=1).astype(np.float64)
    pc = []
    for pn in rep["plain_notes"]:
        if pn["dur"] < 0.14:
            continue
        a, b = pn["onset"] + 0.06, pn["onset"] + pn["dur"] - 0.02
        f0 = 440.0 * 2 ** ((pn["pitch"] - 69) / 12.0)
        c, _, _ = harmonic_cents(monop[int(a * srp):int(b * srp)], srp, f0)
        pc.append(c)
    print(f"== plain: tuning median {np.median(pc):+.1f}, abs median {np.median(np.abs(pc)):.1f}, p5..p95 {np.percentile(pc, 5):+.1f}..{np.percentile(pc, 95):+.1f}")


if __name__ == "__main__":
    main()
