"""Per-note loudness/brightness check + comparison figure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def metrics(mono: np.ndarray, sr: int, a: float, b: float) -> tuple[float, float, float]:
    seg = mono[int(a * sr):int(b * sr)]
    if len(seg) < 256:
        return float("nan"), float("nan"), float("nan")
    rms = float(np.sqrt(np.mean(seg ** 2)))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    cent = float((spec * freqs).sum() / (spec.sum() + 1e-12))
    flat = float(np.exp(np.mean(np.log(spec[: len(spec) // 4] + 1e-12))) / (np.mean(spec[: len(spec) // 4]) + 1e-12))
    return 20 * np.log10(rms + 1e-12), cent, flat


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "blue_skip"
    rep = json.loads(next(folder.glob("*_report.json")).read_text(encoding="utf-8"))
    stem = rep["stem"]
    out = {}
    for name in ("plain", "expressive"):
        x, sr = sf.read(str(folder / f"{stem}_{name}.wav"), always_2d=True)
        out[name] = (x.astype(np.float64), sr)

    xe, sr = out["expressive"]
    me = xe.mean(axis=1)
    print("== expressive per-note (audio middle 50%) ==")
    rows = []
    for pn in rep["expressive_notes"]:
        if pn["mode"] == "staccato":
            a, b = pn["onset"] + 0.015, pn["onset"] + min(pn["dur"] - 0.02, 0.08)
        else:
            span = pn["dur"]
            a = pn["onset"] + min(0.10, 0.2 * span)
            b = pn["end"] - min(0.08, 0.2 * span)
            if b - a < 0.05:
                a, b = pn["onset"] + 0.02, pn["end"] - 0.02
        rms, cent, flat = metrics(me, sr, a, b)
        rows.append((pn, rms, cent, flat))
    for pn, rms, cent, flat in rows:
        print(f"  {pn['index']:2d} p{pn['pitch']} {pn['mode'][:4]:4s} dyn_plan {pn['dyn_db']:+5.1f} dB | audio rms {rms:6.1f} dBFS centroid {cent:6.0f} Hz flat {flat:.4f}")
    # correlation planned dynamics vs measured rms/centroid
    dp = np.array([pn["dyn_db"] for pn, *_ in rows])
    rms = np.array([r for _, r, _, _ in rows])
    cent = np.array([c for _, _, c, _ in rows])
    print(f"corr(planned dyn, measured rms) = {np.corrcoef(dp, rms)[0,1]:.3f}")
    print(f"corr(planned dyn, centroid)     = {np.corrcoef(dp, cent)[0,1]:.3f}")
    # phrase-level averages (only the phrases this score actually has)
    for ph in sorted({r[0]["phrase"] for r in rows}):
        sel = [r for r in rows if r[0]["phrase"] == ph]
        print(f"phrase {ph}: mean rms {np.mean([r[1] for r in sel]):.1f} dBFS, mean centroid {np.mean([r[2] for r in sel]):.0f} Hz, planned dyn {np.mean([r[0]['dyn_db'] for r in sel]):+.1f}")

    # breaths: RMS in the breath window (expressive) vs same gap in plain
    if rep["breaths"]:
        print("== breaths ==")
        for br in rep["breaths"]:
            a, b = br["start"], br["start"] + br["duration"]
            r_b, _, _ = metrics(me, sr, a, b)
            r_p, _, _ = metrics(out["plain"][0].mean(axis=1), out["plain"][1], a, b)
            print(f"  t={a:.2f}..{b:.2f}s expressive {r_b:.1f} dBFS, plain same window {r_p:.1f} dBFS")
        # gap silencing check (after phrase end before breath)
        for br in rep["breaths"]:
            a = br["start"] - 0.18
            r_g, _, _ = metrics(me, sr, a, br["start"] - 0.02)
            print(f"  pre-breath gap t={a:.2f}: {r_g:.1f} dBFS")
    else:
        print("== breaths: none (off by default) ==")

    # ---- figure ----
    fig, axes = plt.subplots(4, 2, figsize=(16, 12), sharex="col")
    xp, srp = out["plain"]
    mp = xp.mean(axis=1)
    for col, (nm, m) in enumerate((("plain", mp), ("expressive", me))):
        S = librosa.amplitude_to_db(np.abs(librosa.stft(m.astype(np.float32), n_fft=2048, hop_length=256)), ref=np.max)
        hop = 256 / sr
        axes[0, col].imshow(S, origin="lower", aspect="auto", extent=[0, len(m) / sr, 0, sr / 2 / 1000], vmin=-80, vmax=0, cmap="magma")
        axes[0, col].set_ylim(0, 8)
        axes[0, col].set_ylabel("kHz")
        axes[0, col].set_title(nm)
        t = np.arange(len(m)) / sr
        win = int(0.03 * sr)
        env = np.sqrt(np.convolve(m ** 2, np.ones(win) / win, mode="same"))
        axes[1, col].plot(t, 20 * np.log10(env + 1e-6), lw=0.6)
        axes[1, col].set_ylim(-70, -5); axes[1, col].set_ylabel("RMS 30ms dBFS"); axes[1, col].grid(alpha=0.3)
        # long window centroid
        cent = librosa.feature.spectral_centroid(y=m.astype(np.float32), sr=sr, n_fft=2048, hop_length=256)[0]
        ct = librosa.frames_to_time(np.arange(len(cent)), sr=sr, hop_length=256)
        axes[2, col].plot(ct, cent, lw=0.7); axes[2, col].set_ylim(400, 3500); axes[2, col].set_ylabel("centroid Hz"); axes[2, col].grid(alpha=0.3)
        # vocal-ish pitch track via harmonic product on log-frequency (use pyin)
        f0 = librosa.pyin(m.astype(np.float32), fmin=150, fmax=720, sr=sr, frame_length=2048, hop_length=512)[0]
        ft = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=512)
        axes[3, col].scatter(ft[~np.isnan(f0)], 69 + 12 * np.log2(f0[~np.isnan(f0)] / 440), s=2)
        axes[3, col].set_ylim(55, 74); axes[3, col].set_ylabel("MIDI pitch"); axes[3, col].set_xlabel("s"); axes[3, col].grid(alpha=0.3)
        if nm == "expressive":
            for r in rows:
                pn = r[0]
                for ax in axes[:, col]:
                    ax.axvline(pn["onset"], color="cyan", alpha=0.18, lw=0.5)
    # mark notes on expressive waveform
    for pn in rep["expressive_notes"]:
        axes[1, 1].text(pn["onset"], -9, str(pn["pitch"]), fontsize=6, color="red", rotation=90, va="top")
    plt.tight_layout()
    png = folder / "analysis.png"
    plt.savefig(png, dpi=90)
    print("saved", png)


if __name__ == "__main__":
    main()
