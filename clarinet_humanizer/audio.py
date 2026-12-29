"""Audio output helpers: loudness normalization, WAV/MP3 export, ffmpeg wrappers."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_LUFS = -16.0
PEAK_CEIL_DB = -1.0


def find_ffmpeg(name: str = "ffmpeg") -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"{name} not found on PATH")
    return exe


def measure_loudness(wav_path: str | Path) -> dict:
    """Measure integrated loudness, true peak and LRA with ffmpeg's EBU R128 meter."""
    cmd = [
        find_ffmpeg("ffmpeg"), "-hide_banner", "-nostats", "-i", str(wav_path),
        "-af", "loudnorm=I=-16:TP=-1:LRA=11:print_format=json", "-f", "null", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    if not m:
        raise RuntimeError(f"loudnorm measurement failed:\n{r.stderr[-800:]}")
    stats = json.loads(m.group(0))
    out = {}
    for k, v in stats.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def _write_float_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    sf.write(str(path), np.clip(audio, -1.5, 1.5), sr, subtype="FLOAT")


def normalize_to_wav(audio: np.ndarray, sr: int, wav_path: str | Path,
                     target_lufs: float = TARGET_LUFS, peak_db: float = PEAK_CEIL_DB,
                     max_iter: int = 3) -> dict:
    """Normalize audio loudness with a static gain (true peak limited) and write a 16-bit WAV."""
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    peak_lin = 10 ** (peak_db / 20.0)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "probe.wav"
        _write_float_wav(tmp, audio, sr)
        stats = measure_loudness(tmp)
        gain_db = target_lufs - float(stats.get("input_i", target_lufs))
        peak_dbfs = 20.0 * np.log10(max(1e-9, float(np.max(np.abs(audio)))))
        # static gain, then cap the peak while preserving musical dynamics
        if peak_dbfs + gain_db > peak_db:
            gain_db = peak_db - peak_dbfs
        out = audio * (10 ** (gain_db / 20.0))
        out = np.clip(out, -peak_lin, peak_lin)
        sf.write(str(wav_path), out, sr, subtype="PCM_16")
        final = measure_loudness(wav_path)
        # one correction pass if the 16-bit / true-peak stage moved the loudness
        err = target_lufs - float(final.get("input_i", target_lufs))
        if abs(err) > 0.6 and abs(err) < 6.0:
            g2 = 10 ** (err / 20.0)
            peak_after = float(np.max(np.abs(out)))
            if peak_after * g2 > peak_lin:
                g2 = peak_lin / max(peak_after, 1e-9)
            out = np.clip(out * g2, -peak_lin, peak_lin)
            sf.write(str(wav_path), out, sr, subtype="PCM_16")
            final = measure_loudness(wav_path)
        final["applied_gain_db"] = gain_db
    return final


def encode_mp3(wav_path: str | Path, mp3_path: str | Path, bitrate: str = "192k") -> Path:
    wav_path, mp3_path = Path(wav_path), Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", bitrate,
        "-ar", "44100", "-ac", "2", "-id3v2_version", "3",
        "-metadata", f"title={mp3_path.stem}",
        str(mp3_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not mp3_path.exists():
        raise RuntimeError(f"mp3 encode failed: {r.stderr[-500:]}")
    return mp3_path


def probe(path: str | Path) -> dict:
    cmd = [
        find_ffmpeg("ffprobe"), "-v", "error", "-show_entries",
        "format=duration,bit_rate:stream=codec_name,sample_rate,channels",
        "-of", "json", str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return {}
    d = json.loads(r.stdout)
    fmt = d.get("format", {})
    st = (d.get("streams") or [{}])[0]
    return {
        "duration": float(fmt.get("duration", 0.0)),
        "bit_rate": int(fmt.get("bit_rate", 0) or 0),
        "codec": st.get("codec_name"),
        "sample_rate": int(st.get("sample_rate", 0) or 0),
        "channels": int(st.get("channels", 0) or 0),
    }
