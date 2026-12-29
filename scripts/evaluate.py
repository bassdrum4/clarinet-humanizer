"""Analyse rendered WAVs: loudness, envelopes, brightness, timing and pitch behaviour."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def _db(x: float) -> float:
    return float(20.0 * np.log10(max(1e-9, x)))


def frame_features(x: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 256) -> dict:
    mono = x.mean(axis=1).astype(np.float32)
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop))
    rms = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop)[0]
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    return {"times": times, "rms": rms, "cent": cent, "flat": flat}


def summarize_wav(path: Path, report: dict | None = None) -> dict:
    x, sr = sf.read(str(path), always_2d=True)
    x = x.astype(np.float64)
    dur = len(x) / sr
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    dc = float(np.mean(x, axis=0).max())
    feats = frame_features(x, sr)
    rms_db = 20 * np.log10(feats["rms"] + 1e-9)
    active = rms_db > rms_db.max() - 35
    cent = feats["cent"][active]
    # click check: largest second difference (isolated discontinuities)
    d2 = np.abs(np.diff(x, n=2, axis=0)).max(axis=1)
    out = {
        "path": str(path), "sr": sr, "dur": round(dur, 3), "peak_db": round(_db(peak), 2),
        "rms_db": round(_db(rms), 2), "crest_db": round(_db(peak) - _db(rms), 2),
        "stereo_corr": round(corr, 3), "dc": round(dc, 6),
        "loud_range_db": round(float(np.percentile(rms_db[active], 98) - np.percentile(rms_db[active], 5)), 2),
        "centroid_med": round(float(np.median(cent)), 0),
        "centroid_p10": round(float(np.percentile(cent, 10)), 0),
        "centroid_p90": round(float(np.percentile(cent, 90)), 0),
        "max_d2": round(float(d2.max()), 4),
        "leading_silence": round(float(np.argmax(np.abs(x).max(axis=1) > 0.002) / sr), 3),
    }
    # trailing silence
    above = np.where(np.abs(x).max(axis=1) > 0.001)[0]
    out["trailing_silence"] = round(float((len(x) - above[-1]) / sr), 2) if len(above) else round(dur, 2)
    # per-note pitch check using the performance notes
    if report:
        notes = report.get("expressive_notes", [])
        cents_med = []
        note_rows = []
        for pn in notes:
            if pn["mode"] == "staccato":
                continue
            span = pn["end"] - pn["onset"]
            if span < 0.16:
                continue
            a = pn["onset"] + min(0.10, 0.25 * span)
            b = pn["onset"] + max(0.13, 0.80 * span)
            seg = x[int(a * sr): int(b * sr)].mean(axis=1)
            if len(seg) < 2048:
                continue
            f0 = librosa.pyin(seg.astype(np.float32), fmin=120, fmax=900, sr=sr, frame_length=2048, hop_length=256)[0]
            f0 = f0[~np.isnan(f0)]
            if len(f0) == 0:
                continue
            target = 440.0 * 2 ** ((pn["pitch"] - 69) / 12.0)
            cents = 1200 * np.log2(f0 / target)
            cents_med.append(float(np.median(cents)))
            note_rows.append({"idx": pn["index"], "pitch": pn["pitch"], "mode": pn["mode"],
                              "cents_med": round(float(np.median(cents)), 1),
                              "cents_std": round(float(np.std(cents)), 1),
                              "cents_span": round(float(np.percentile(cents, 95) - np.percentile(cents, 5)), 1)})
        out["note_pitch"] = note_rows
        if cents_med:
            out["pitch_bias_med"] = round(float(np.median(cents_med)), 1)
            out["pitch_bias_absmed"] = round(float(np.median(np.abs(cents_med))), 1)
    # coarse envelope timeline (0.25 s RMS dB) for a quick look
    win = int(0.25 * sr)
    seg = x[: len(x) // win * win].mean(axis=1)
    env = 20 * np.log10(np.sqrt(np.mean(seg.reshape(-1, win) ** 2, axis=1)) + 1e-9)
    out["env_250ms_db"] = [round(float(v), 1) for v in env]
    return out


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "blue_skip"
    rep_path = next(folder.glob("*_report.json"))
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    result = {}
    for name in ("plain", "expressive"):
        wav = folder / f"{report['stem']}_{name}.wav"
        if wav.exists():
            s = summarize_wav(wav, report if name == "expressive" else None)
            result[name] = s
            print(f"== {name} ==")
            for k, v in s.items():
                if k in ("note_pitch", "env_250ms_db"):
                    continue
                print(f"  {k}: {v}")
            print("  env:", " ".join(f"{v:.0f}" for v in s["env_250ms_db"]))
            if "note_pitch" in s:
                print("  note pitch (cents med/std/span):")
                for r in s["note_pitch"]:
                    print(f"    {r['idx']:2d} p{r['pitch']} {r['mode'][:4]:4s} med {r['cents_med']:6.1f} std {r['cents_std']:5.1f} span {r['cents_span']:5.1f}")
    # compare
    if "plain" in result and "expressive" in result:
        p, e = result["plain"], result["expressive"]
        print("== differences (expressive - plain) ==")
        for k in ("dur", "loud_range_db", "centroid_med", "centroid_p10", "centroid_p90", "crest_db", "max_d2"):
            print(f"  {k}: {e[k] - p[k]:+.2f}")

    # timing table
    print("== timing (expressive vs written) ==")
    for pn in report["expressive_notes"]:
        off = pn["onset"] - pn["written_onset"]
        print(f"  {pn['index']:2d} p{pn['pitch']} {pn['mode'][:4]:4s} onset {pn['onset']:6.3f} (written {pn['written_onset']:6.3f}, {off*1000:+6.1f} ms) "
              f"dur {pn['dur']:5.3f} dyn {pn['dyn_db']:+5.1f} int {pn['intonation_cents']:+4.1f}c vib {pn['vibrato_depth']:4.1f}c")
    (folder / "evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
