"""Sample-based clarinet synthesizer.

Renders a Performance using the free VSCO 2 Community Edition clarinet samples
(CC0): three dynamic layers of long sustains and three velocity layers / two
round-robins of staccato notes.

Each score note is played from one sustain sample of layer 3 (the three dynamic
layers are separate recordings, so they are never summed), chosen from the
harmonically richest root within a few semitones of the written pitch, with
continuous loudness gain, vibrato, intonation, legato glides and envelopes
shaped in software.  Tongued notes get a short staccato attack transient; a fixed
tone EQ, a short room reverb and a faint room-tone bed, plus optional breath
noises between phrases, complete the sound.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from .performance import DYN_MF, Performance, PerfNote, _smoothstep

SR = 44100
REF_RMS = 0.1                       # RMS of the loudest dynamic layer (forte)
LAYER_DB = np.array([-7.0, -3.5, 0.0])
ATTACK_FACTOR = 0.85                # normalized stac RMS relative to sustain RMS

# VSCO names its clarinet samples one octave below their sounding pitch.
# These are the measured sounding pitches (A4 = 440 Hz).
SAMPLE_ROOT_MIDI = {
    "A#2": 58, "D2": 50, "D3": 62, "D4": 74, "D5": 86, "F2": 53, "F3": 65,
    "F4": 77, "F#5": 89, "F5": 89, "A#3": 70, "A#4": 82,
}

_FILE_RE = re.compile(r"DCClar_(susLong|stac)_([A-G]#?[0-9])_v([123])_rr([12])_sum\.wav$")


def _stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return np.asarray(x, dtype=np.float32)


def _stereo_rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _steady_start(x: np.ndarray, sr: int, plateau: float) -> float:
    """First time (s) after which the sample stays near its plateau loudness."""
    n = int(0.02 * sr)
    mono = x.mean(axis=1)
    m = len(mono) // n
    e = 20.0 * np.log10(np.sqrt(np.mean((mono[: m * n].reshape(m, n) ** 2), axis=1)) + 1e-12)
    plateau_db = 20.0 * math.log10(plateau + 1e-12)
    ok = (e > plateau_db - 1.6) & (e < plateau_db + 1.3)
    run = 0
    best = 0.15
    for k in range(len(e)):
        if ok[k]:
            run += 1
            if run >= 16:  # 0.32 s stable
                best = (k - 15) * 0.02
                break
        else:
            run = 0
    return float(np.clip(best, 0.12, 1.1))


def _harmonic_stats(x: np.ndarray, sr: int, f0: float) -> tuple[float, float]:
    """(harmonic richness in dB, fundamental share) of the steady part of a sustain recording.

    Richness is the share of energy in H2..H8 (dB); the fundamental share tells whether the
    recording still has a normal clarinet tone (fundamental strongest) or is octave-heavy.
    """
    a = int(1.2 * sr)
    b = min(len(x) - int(0.15 * sr), a + int(1.2 * sr))
    mono = x[a:b].mean(axis=1).astype(np.float64)
    if len(mono) < 2048:
        return -60.0, 1.0
    n_fft = 1 << 16
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    h1 = 0.0
    upper = 0.0
    for k in range(1, 9):
        tgt = f0 * k
        if tgt > sr * 0.45:
            break
        lo = np.searchsorted(freqs, tgt * 0.97)
        hi = np.searchsorted(freqs, tgt * 1.03)
        e = float(spec[lo:hi].sum())
        if k == 1:
            h1 = e
        else:
            upper += e
    tot = h1 + upper
    if tot <= 0:
        return -60.0, 1.0
    return float(10.0 * np.log10(max(upper / tot, 1e-9))), float(h1 / tot)


def _harmonic_cents(mono: np.ndarray, sr: int, f0: float, harmonics=(1, 2, 3, 4, 5)) -> tuple[float, float]:
    """Estimate tuning deviation (cents) from the strongest harmonic peak near k*f0."""
    n = len(mono)
    if n < 256:
        return 0.0, 0.0
    n_fft = 1 << 18
    spec = np.abs(np.fft.rfft(mono * np.hanning(n), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    best = None
    for k in harmonics:
        tgt = f0 * k
        if tgt > sr * 0.42:
            continue
        lo = np.searchsorted(freqs, tgt * 0.94)
        hi = np.searchsorted(freqs, tgt * 1.06)
        if hi <= lo + 2:
            continue
        j = int(np.argmax(spec[lo:hi])) + lo
        if j <= 0 or j >= len(spec) - 1:
            continue
        a, b, c = np.log(spec[j - 1] + 1e-12), np.log(spec[j] + 1e-12), np.log(spec[j + 1] + 1e-12)
        den = a - 2 * b + c
        delta = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        fp = (j + delta) * sr / n_fft
        if best is None or spec[j] > best[0]:
            best = (float(spec[j]), float(fp / k))
    if best is None:
        return 0.0, 0.0
    return float(1200.0 * np.log2(best[1] / f0)), best[0]


def _resample_speed(x: np.ndarray, speed: float) -> np.ndarray:
    """Resample so the sample plays at `speed` (pitch and tempo scale by speed).

    resample_poly(x, up, down) compresses time by up/down, so to play faster
    (speed > 1) the ratio passed to it must be 1/speed.
    """
    if abs(speed - 1.0) < 1e-4:
        return x
    frac = Fraction(1.0 / float(speed)).limit_denominator(4000)
    if frac.numerator == frac.denominator:
        return x
    y = resample_poly(x, frac.numerator, frac.denominator, axis=0)
    return np.asarray(y, dtype=np.float32)


@dataclass
class SampleSet:
    sr: int
    sus: dict[tuple[int, int], np.ndarray]
    stac: dict[tuple[int, int, int], np.ndarray]
    steady_off: dict[tuple[int, int], float]
    roots: list[int]
    tuning_cents: dict[tuple, float] = field(default_factory=dict)
    richness: dict[tuple[int, int], float] = field(default_factory=dict)
    fundamental_share: dict[tuple[int, int], float] = field(default_factory=dict)
    max_root_shift: int = 4             # largest pitch shift (semitones) allowed when choosing a root
    root_shift_penalty: float = 1.5     # richness (dB) a root must gain per semitone of shift
    octave_heavy_penalty: float = 12.0  # richness penalty when the fundamental is weaker than the harmonics

    def nearest_root(self, pitch: int, layer: int = 3) -> int:
        """Root whose sustain is harmonically richest for this pitch within a small pitch shift.

        The VSCO sustains differ a lot from root to root: some layer-3 sustains are full and
        reedy (e.g. Bb3, F4, Bb4, D5), while several others are dull (layers 1-2 nearly pure
        fundamentals) and a few layer-3 samples are octave-heavy (strong 2nd harmonic, weak
        fundamental).  Pick the richest recording among the roots within `max_root_shift`
        semitones, with a penalty per semitone so a slightly duller native root still beats
        a large shift, and skip octave-heavy samples whose fundamental is weak (they sound
        an octave too high).  Ties go to the nearest root.
        """
        cands = [r for r in self.roots if abs(r - pitch) <= self.max_root_shift]
        if not cands:
            return min(self.roots, key=lambda r: (abs(r - pitch), r))

        def score(r: int) -> float:
            rich = self.richness.get((r, layer))
            if rich is None:
                vals = [self.richness[(r, l)] for l in (3, 2, 1) if (r, l) in self.richness]
                rich = max(vals) if vals else -30.0
            h1_share = self.fundamental_share.get((r, layer), 1.0)
            pen = self.octave_heavy_penalty if h1_share < 0.45 else 0.0
            return rich - self.root_shift_penalty * abs(r - pitch) - pen

        return max(cands, key=lambda r: (score(r), -abs(r - pitch), -r))


def load_samples(assets_dir: str | Path, sr: int = SR) -> SampleSet:
    base = Path(assets_dir)
    sus: dict[tuple[int, int], np.ndarray] = {}
    stac_raw: dict[tuple[int, int, int], np.ndarray] = {}
    steady: dict[tuple[int, int], float] = {}
    raw_sus: dict[tuple[int, int], np.ndarray] = {}
    for folder in ("susLong", "stac"):
        d = base / folder
        if not d.is_dir():
            raise FileNotFoundError(f"missing sample folder: {d}")
        for f in sorted(d.glob("*.wav")):
            m = _FILE_RE.search(f.name)
            if not m:
                continue
            kind, token, layer, rr = m.groups()
            layer = int(layer)
            rr = int(rr)
            root = SAMPLE_ROOT_MIDI[token]
            x, file_sr = sf.read(str(f), always_2d=True)
            x = _stereo(x)
            if file_sr != sr:
                idx = np.linspace(0, len(x) - 1, int(round(len(x) * sr / file_sr)))
                x = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], axis=1).astype(np.float32)
            if kind == "susLong":
                raw_sus[(root, layer)] = x
            else:
                stac_raw[(root, layer, rr)] = x

    tuning: dict[tuple, float] = {}
    richness: dict[tuple, float] = {}
    h1_share: dict[tuple, float] = {}
    for (root, layer), x in raw_sus.items():
        # The VSCO sustain layers are close to A440 but a few cents apart; tune each
        # recording to the nominal pitch of its root so notes sit reliably in tune.
        f0 = 440.0 * 2 ** ((root - 69) / 12.0)
        a = int(1.2 * sr) if len(x) > int(2.2 * sr) else 0
        b = min(len(x) - int(0.15 * sr), a + int(0.8 * sr))
        c, _ = _harmonic_cents(x[a:b].mean(axis=1).astype(np.float64), sr, f0, (1, 2, 3, 4, 5))
        c = float(np.clip(c, -12.0, 12.0))
        tuning[(root, layer)] = c
        x = _resample_speed(x, 2 ** (-c / 1200.0))
        a2, b2 = int(1.5 * sr), min(len(x) - int(0.2 * sr), int(4.5 * sr))
        plateau = _stereo_rms(x[a2:b2])
        target = REF_RMS * 10 ** (LAYER_DB[layer - 1] / 20.0)
        sus[(root, layer)] = (x * (target / max(plateau, 1e-9))).astype(np.float32)
        steady[(root, layer)] = _steady_start(x, sr, plateau)
        richness[(root, layer)], h1_share[(root, layer)] = _harmonic_stats(x, sr, f0)

    # normalize stac samples; trim leading silence; centre their (naturally scooped) tuning
    stac: dict[tuple[int, int, int], np.ndarray] = {}
    for (root, layer, rr), x in stac_raw.items():
        f0 = 440.0 * 2 ** ((root - 69) / 12.0)
        peak = float(np.max(np.abs(x)))
        on = int(np.argmax(np.abs(x).max(axis=1) > 0.08 * peak)) if peak > 0 else 0
        b = min(len(x), on + int(0.13 * sr))
        c, _ = _harmonic_cents(x[on:b].mean(axis=1).astype(np.float64), sr, f0, (1, 2, 3, 4))
        c = float(np.clip(c, -45.0, 45.0))
        tuning[(root, layer, rr)] = c
        x = _resample_speed(x, 2 ** (-c / 1200.0))
        peak = float(np.max(np.abs(x)))
        idx = np.argmax(np.abs(x).max(axis=1) > 0.015 * peak) if peak > 0 else 0
        start = max(0, idx - int(0.002 * sr))
        x = x[start:]
        n = min(len(x), int(0.15 * sr))
        target = REF_RMS * 10 ** (LAYER_DB[layer - 1] / 20.0) * ATTACK_FACTOR
        r = _stereo_rms(x[:n])
        stac[(root, layer, rr)] = (x * (target / max(r, 1e-9))).astype(np.float32)

    # fill missing stac layers (e.g. D5 has no v1) from another layer of the same root
    roots = sorted({r for r, _ in sus.keys()})
    for root in roots:
        for layer in (1, 2, 3):
            for rr in (1, 2):
                if (root, layer, rr) in stac:
                    continue
                for alt in (2, 3, 1):
                    if (root, alt, rr) in stac:
                        stac[(root, layer, rr)] = stac[(root, alt, rr)].copy()
                        break
    return SampleSet(sr=sr, sus=sus, stac=stac, steady_off=steady, roots=roots, tuning_cents=tuning,
                     richness=richness, fundamental_share=h1_share)


# ---------------------------------------------------------------------------
# dynamics helpers
# ---------------------------------------------------------------------------

def amp_at(D_db: float) -> float:
    """Target linear RMS amplitude for a dynamic level (dB relative to forte)."""
    return REF_RMS * 10 ** (D_db / 20.0)


def nearest_layer(D_db: float) -> int:
    """Layer number (1..3) whose natural dynamic is closest to D_db."""
    return int(np.argmin(np.abs(LAYER_DB - float(D_db)))) + 1


def sustain_layer(D_db: float) -> int:
    """Sustain layer used for every dynamic level.

    VSCO's three sustain layers are separate recordings whose brightness rises steeply with
    layer: layer 1 is nearly a pure fundamental on several roots (3rd harmonic 40 dB down)
    and layer 2 is still mellow, while layer 3 carries the full clarinet harmonics.  Soft
    clarinet notes are not sine tones, so every sustain is played from the rich layer 3 and
    the planned dynamic is reached with gain (plus the small dynamic brightness shelf),
    which also keeps the timbre consistent from note to note.
    """
    return 3


def layer_gain(D_db: float, layer: int) -> float:
    """Linear gain that turns a layer at its own level into level D_db."""
    return 10 ** ((float(D_db) - float(LAYER_DB[layer - 1])) / 20.0)


def brightness_tilt(D_db, params) -> np.ndarray:
    """High-shelf tilt (dB) for a dynamic curve.

    Above the mf reference: `dyn_brightness` dB per dB (louder is brighter).
    Below it: only `soft_brightness` dB per dB, so soft notes stay light, not heavy.
    """
    d = np.asarray(D_db, dtype=np.float64) - DYN_MF
    return (np.maximum(d, 0.0) * float(params.dyn_brightness)
            + np.minimum(d, 0.0) * float(params.soft_brightness))


def _rms_gain(sig: np.ndarray, target_rms: float) -> float:
    """Gain that scales the RMS of `sig` to `target_rms` (1.0 for silent input)."""
    if len(sig) == 0:
        return 1.0
    rms = float(np.sqrt(np.mean(np.square(sig, dtype=np.float64))))
    return target_rms / rms if rms > 1e-9 else 1.0


# ---------------------------------------------------------------------------
# pitch / vibrato curves
# ---------------------------------------------------------------------------

def _vib_env(pn: PerfNote, local: np.ndarray) -> np.ndarray:
    if pn.vibrato_depth <= 1e-4:
        return np.zeros_like(local)
    span = max(0.1, pn.end - pn.onset)
    up = _smoothstep((local - pn.vibrato_delay) / max(1e-3, pn.vibrato_ramp))
    fade_start = max(pn.vibrato_delay + pn.vibrato_ramp * 0.7, 0.72 * span)
    fade = np.clip((span - local) / max(1e-3, span - fade_start), 0.0, 1.0)
    return up * _smoothstep(fade)


def _vib_phase(pn: PerfNote, local: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Vibrato phase with a slow frequency wobble so the vibrato is not a pure sine."""
    phase = 2 * np.pi * pn.vibrato_rate * local + offset
    if pn.vibrato_fm > 1e-6:
        phase = phase + pn.vibrato_fm * np.sin(2 * np.pi * pn.vibrato_fm_rate * local + pn.vibrato_fm_phase)
    return phase


def pitch_cents(pn: PerfNote, t: np.ndarray) -> np.ndarray:
    local = t - pn.onset
    cents = pn.intonation_cents + pn.drift_cents * np.sin(2 * np.pi * pn.drift_freq * local + pn.drift_phase)
    if abs(pn.scoop_cents) > 1e-6 and pn.scoop_s > 1e-4:
        cents = cents + pn.scoop_cents * (1.0 - _smoothstep(local / pn.scoop_s))
    if pn.vibrato_depth > 1e-4:
        env = _vib_env(pn, local)
        cents = cents + pn.vibrato_depth * env * np.sin(_vib_phase(pn, local))
    if pn.is_final:
        u = np.clip(local / max(1e-3, pn.end - pn.onset), 0.0, 1.25)
        cents = cents - 4.5 * _smoothstep((u - 0.45) / 0.55)
    if pn.legato_to_next and pn.glide_ms > 0 and pn.next_onset is not None:
        t0 = pn.next_onset - pn.glide_ms / 1000.0
        t1 = pn.next_onset - 0.004
        g = _smoothstep((t - t0) / max(1e-4, t1 - t0))
        cents = cents + g * pn.glide_cents
    return cents


def _vib_amp_db(pn: PerfNote, t: np.ndarray) -> np.ndarray:
    if pn.vib_amp_db <= 1e-4 or pn.vibrato_depth <= 1e-4:
        return np.zeros_like(t)
    local = t - pn.onset
    env = _vib_env(pn, local)
    return pn.vib_amp_db * env * np.sin(_vib_phase(pn, local, 0.5 * np.pi))


# ---------------------------------------------------------------------------
# sample reading
# ---------------------------------------------------------------------------

def _read_sample(sample: np.ndarray, pos: np.ndarray) -> np.ndarray:
    n = len(sample)
    pos = np.clip(pos, 0.0, n - 1.001)
    i0 = pos.astype(np.int64)
    frac = (pos - i0).astype(np.float32)[:, None]
    return sample[i0] * (1.0 - frac) + sample[i0 + 1] * frac


def _ensure_length(sample: np.ndarray, start: float, needed: int, sr: int) -> np.ndarray:
    """Extend a sample by crossfade-looping its tail so arbitrary read positions stay valid."""
    if start + needed <= len(sample) - 2:
        return sample
    xf = int(0.14 * sr)
    loop_a = int(start + 0.35 * sr)
    period = len(sample) - xf - 1 - loop_a
    if period <= xf * 2:
        return sample
    out = sample.copy()
    w = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
    while len(out) < start + needed + 8:
        chunk = sample[loop_a: loop_a + period + xf].copy()
        out[-xf:] = out[-xf:] * np.cos(w * np.pi / 2) + chunk[:xf] * np.sin(w * np.pi / 2)
        out = np.concatenate([out, chunk[xf:]], axis=0)
    return out


# ---------------------------------------------------------------------------
# note rendering
# ---------------------------------------------------------------------------

def _render_sustain(pn: PerfNote, perf: Performance, S: SampleSet, buf: np.ndarray,
                    rng: np.random.Generator, sr: int) -> None:
    # legato crossfade: the incoming note fades in over attack_s centred on its onset,
    # the outgoing note fades out over release_s centred on its end (= next onset)
    lead = 0.5 * pn.attack_s if pn.legato_from_prev else 0.0
    t0 = pn.onset - lead
    t1 = pn.end + (0.5 * pn.release_s if pn.legato_to_next else 0.0)
    n = int(round((t1 - t0) * sr))
    if n <= 16:
        return
    t = t0 + np.arange(n, dtype=np.float64) / sr
    cents = pitch_cents(pn, t)
    D_t = np.interp(t, perf.dyn_grid_t, perf.dyn_grid_db)
    D = D_t + _vib_amp_db(pn, t)

    # every note uses the rich layer 3 sustain (see sustain_layer) and reaches its dynamic with
    # gain; choose the root with the richest, most clarinet-like layer-3 sustain near the pitch
    a_i = int(np.clip((pn.onset - t0) * sr, 0, n - 1))
    b_i = int(np.clip((pn.end - t0) * sr, a_i + 1, n))
    d_mean = float(np.mean(D_t[a_i:b_i]))
    layer = sustain_layer(d_mean)
    root = S.nearest_root(pn.pitch, layer)
    if (root, layer) not in S.sus:
        root = min(S.roots, key=lambda r: (abs(r - pn.pitch), r))
        layer = next((k for k in (3, 2, 1) if (root, k) in S.sus), layer)
    rate = np.power(2.0, ((pn.pitch - root) + cents / 100.0) / 12.0) * (S.sr / sr)
    smp = S.sus[(root, layer)]
    start = S.steady_off[(root, layer)] * S.sr
    pos = start + np.concatenate([[0.0], np.cumsum(rate[:-1])])
    ext = _ensure_length(smp, start, int(pos[-1] - start) + 8, S.sr)
    sig = _read_sample(ext, pos)
    # calibrate the recording's own level drift so the note sits at its planned dynamic
    layer_target = REF_RMS * 10.0 ** (LAYER_DB[layer - 1] / 20.0)
    cal = _rms_gain(sig[a_i:b_i], layer_target)
    gain = (np.power(10.0, (D - LAYER_DB[layer - 1]) / 20.0) * cal).astype(np.float32)

    # amplitude envelope: attack, release
    env = np.ones(n, dtype=np.float32)
    u = np.clip((t - t0) / max(1e-3, pn.attack_s), 0.0, 1.0)
    if pn.legato_from_prev:
        env *= np.sin(0.5 * np.pi * _smoothstep(u)).astype(np.float32)
    else:
        env *= _smoothstep(u).astype(np.float32)
    rel = max(0.01, pn.release_s)
    r_start = t1 - rel
    u = np.clip((t - r_start) / rel, 0.0, 1.0)
    env *= np.cos(0.5 * np.pi * _smoothstep(u)).astype(np.float32)

    out = sig * (env * gain)[:, None]

    # dynamics -> brightness, following the loudness curve in time: louder is brighter, softer is
    # only a little darker; the final note lifts gently as it fades (light, sweet ending)
    if perf.kind == "expressive":
        tilt_t = brightness_tilt(D_t, perf.params)
        if pn.is_final or pn.is_phrase_final:
            u_end = np.clip((t - pn.onset) / max(1e-3, pn.end - pn.onset), 0.0, 1.0)
            if pn.is_final:
                tilt_t = tilt_t + float(perf.params.ending_lighten_db) * _smoothstep(u_end)
            else:
                tilt_t = tilt_t + float(perf.params.phrase_end_lighten_db) * _smoothstep((u_end - 0.35) / 0.65)
    else:
        tilt_t = np.zeros_like(D_t, dtype=np.float64)
    if float(np.max(np.abs(tilt_t))) > 1e-4:
        sos_shelf = butter(1, 1800.0, btype="lowpass", fs=sr, output="sos")
        low = sosfilt(sos_shelf, out, axis=0)
        high_gain = np.power(10.0, tilt_t / 20.0).astype(np.float32)
        out = low + (out - low) * high_gain[:, None]

    # attack transient from a staccato sample for tongued notes
    if pn.mode == "tongued" and pn.attack_layer_gain > 0.0:
        d_on = float(np.interp(pn.onset + 0.04, perf.dyn_grid_t, perf.dyn_grid_db))
        l_atk = sustain_layer(d_on)
        rr = 1 if rng.random() < 0.5 else 2
        smp_a = S.stac.get((root, l_atk, rr))
        if smp_a is None:
            smp_a = S.stac.get((root, l_atk, 1))
        if smp_a is not None:
            m = int(0.17 * sr)
            t_atk = pn.onset + np.arange(m, dtype=np.float64) / sr
            c_atk = pitch_cents(pn, t_atk)
            rate_atk = np.power(2.0, ((pn.pitch - root) + c_atk / 100.0) / 12.0) * (S.sr / sr)
            pos_atk = np.concatenate([[0.0], np.cumsum(rate_atk[:-1])])
            ext_a = _ensure_length(smp_a, 0.0, int(pos_atk[-1]) + 8, S.sr)
            blend = _read_sample(ext_a, pos_atk)
            scale = pn.attack_layer_gain * layer_gain(d_on, l_atk) / ATTACK_FACTOR
            u2 = (np.arange(m) / sr - 0.050) / 0.080
            atk_env = 1.0 - _smoothstep(u2)
            fi = max(8, int(0.002 * sr))
            atk_env[:fi] *= np.linspace(0.0, 1.0, fi)
            blend *= (scale * atk_env).astype(np.float32)[:, None]
            mm = min(m, n)
            out[:mm] += blend[:mm]

    i0 = int(round(t0 * sr))
    if i0 < 0:
        out = out[-i0:]
        i0 = 0
    i1 = min(len(buf), i0 + len(out))
    if i1 > i0:
        buf[i0:i1] += out[: i1 - i0]


def _render_staccato(pn: PerfNote, perf: Performance, S: SampleSet, buf: np.ndarray,
                     rng: np.random.Generator, sr: int) -> None:
    root = S.nearest_root(pn.pitch)
    dur = pn.end - pn.onset
    n = int(round((dur + 0.03) * sr))
    if n <= 16:
        return
    d_c = float(np.interp(pn.onset + 0.035, perf.dyn_grid_t, perf.dyn_grid_db))
    layer = nearest_layer(d_c)
    rr = 1 if rng.random() < 0.5 else 2
    smp = S.stac.get((root, layer, rr))
    if smp is None:
        smp = S.stac.get((root, layer, 1))
    if smp is None:
        smp = S.stac.get((root, 2, 1))
    if smp is None:
        return
    used_layer = layer if ((root, layer, rr) in S.stac or (root, layer, 1) in S.stac) else 2
    scale = layer_gain(d_c, used_layer) / ATTACK_FACTOR
    cents = pn.intonation_cents
    rate = float(np.power(2.0, ((pn.pitch - root) + cents / 100.0) / 12.0) * (S.sr / sr))
    pos = np.arange(n, dtype=np.float64) * rate
    ext = _ensure_length(smp, 0.0, int(pos[-1]) + 8, S.sr)
    blend = _read_sample(ext, pos)
    # calibrate the staccato recording's level against the planned dynamic (main body RMS);
    # this keeps a shortened note's peak near the planned level even when its tail is cut
    w_a, w_b = int(0.012 * sr), min(n, int(0.085 * sr))
    if w_b > w_a:
        scale *= _rms_gain(blend[w_a:w_b], REF_RMS * 10.0 ** (d_c / 20.0))
    env = np.ones(n, dtype=np.float32)
    fi = max(8, int(0.003 * sr))
    env[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    end_idx = int(round(dur * sr))
    rel_n = max(8, int(pn.release_s * sr))
    r0 = max(0, end_idx - rel_n)
    u = np.clip((np.arange(n) - r0) / rel_n, 0.0, 1.0)
    env *= np.cos(0.5 * np.pi * _smoothstep(u)).astype(np.float32)
    blend *= (scale * env).astype(np.float32)[:, None]
    i0 = int(round(pn.onset * sr))
    i1 = min(len(buf), i0 + n)
    if i1 > i0:
        buf[i0:i1] += blend[: i1 - i0]


# ---------------------------------------------------------------------------
# breath noise, room reverb, mix
# ---------------------------------------------------------------------------

def _breath_noise(n: int, rng: np.random.Generator, sr: int, center: float, width: float) -> np.ndarray:
    """Band-limited breath noise with a soft formant emphasis around `center` Hz."""
    x = rng.normal(0.0, 1.0, n)
    lo = max(120.0, center * (1.0 - width))
    hi = min(sr * 0.45, center * (1.0 + 2.0 * width))
    sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    y = sosfilt(sos, x)
    y /= max(1e-9, float(np.sqrt(np.mean(y ** 2))))
    f_lo, f_hi = max(150.0, center * 0.82), min(sr * 0.45, center * 1.20)
    if f_hi > f_lo * 1.05:
        sos2 = butter(2, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
        y2 = sosfilt(sos2, x)
        y2 /= max(1e-9, float(np.sqrt(np.mean(y2 ** 2))))
        y = y + 0.35 * y2
    return y / max(1e-9, float(np.sqrt(np.mean(y ** 2))))


def _add_breaths(buf: np.ndarray, perf: Performance, sr: int, rng: np.random.Generator) -> None:
    for b in perf.breaths:
        n = int(round(b.duration * sr))
        if n < 64:
            continue
        u = np.linspace(0.0, 1.0, n)
        # inhale: quick rise, then a longer easing fall with a slight natural unevenness
        shape = _smoothstep(u / 0.34) * (1.0 - _smoothstep((u - 0.54) / 0.46))
        shape *= 1.0 + 0.07 * np.sin(2 * np.pi * 1.7 * u + b.pan * 9.0)
        a = _breath_noise(n, rng, sr, b.center, b.width)
        c = _breath_noise(n, rng, sr, b.center, b.width)
        centre = 0.75 * a + 0.25 * c
        side = 0.35 * (a - c)
        gl = float(np.sqrt(0.5 * (1.0 - b.pan)))
        gr = float(np.sqrt(0.5 * (1.0 + b.pan)))
        left = centre * gl + side * gr
        right = centre * gr - side * gl
        sig = np.stack([left, right], axis=1)
        sig /= max(1e-9, float(np.sqrt(np.mean(sig ** 2))))
        sig *= (b.level * shape).astype(np.float32)[:, None]
        i0 = int(round(b.start * sr))
        i1 = min(len(buf), i0 + n)
        if i0 >= 0 and i1 > i0:
            buf[i0:i1] += sig[: i1 - i0]


def make_room_ir(sr: int = SR, rt60: float = 0.90, predelay: float = 0.012,
                 length: float = 1.5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(length * sr)
    t = np.arange(n, dtype=np.float64) / sr
    early = np.zeros((n, 2), dtype=np.float64)
    for _ in range(14):
        delay = predelay * 0.4 + rng.uniform(0.004, 0.065)
        idx = int(delay * sr)
        if idx >= n:
            continue
        gain = rng.uniform(0.35, 0.85) * math.exp(-delay * 18.0) * (1.0 if rng.random() < 0.5 else -1.0)
        pan = rng.uniform(-1.0, 1.0)
        early[idx, 0] += gain * math.sqrt(0.5 * (1.0 - pan))
        early[idx, 1] += gain * math.sqrt(0.5 * (1.0 + pan))
    noise = rng.normal(0.0, 1.0, (n, 2))
    env = np.where(t >= predelay, 10 ** (-3.0 * (t - predelay) / rt60), 0.0)
    sos_lp = butter(2, 4200.0, btype="lowpass", fs=sr, output="sos")
    low = sosfilt(sos_lp, noise, axis=0)
    high = noise - low
    tail = (low * env[:, None] + high * (env[:, None] ** 1.5) * 0.8) * 0.55
    ramp = _smoothstep((t - predelay) / 0.015)
    tail *= ramp[:, None]
    ir = early + tail
    ir /= math.sqrt(float(np.sum(ir ** 2)))
    return ir.astype(np.float32)


def _peaking_sos(f0: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    """RBJ peaking-EQ biquad as one second-order section."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * A, -2.0 * cosw, 1.0 - alpha * A
    a0, a1, a2 = 1.0 + alpha / A, -2.0 * cosw, 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _low_shelf_sos(f0: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    """RBJ low-shelf biquad as one second-order section."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)
    two = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) - (A - 1.0) * cosw + two)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cosw)
    b2 = A * ((A + 1.0) - (A - 1.0) * cosw - two)
    a0 = (A + 1.0) + (A - 1.0) * cosw + two
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cosw)
    a2 = (A + 1.0) + (A - 1.0) * cosw - two
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _high_shelf_sos(f0: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    """RBJ high-shelf biquad as one second-order section."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)
    two = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cosw + two)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosw)
    b2 = A * ((A + 1.0) + (A - 1.0) * cosw - two)
    a0 = (A + 1.0) - (A - 1.0) * cosw + two
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosw)
    a2 = (A + 1.0) - (A - 1.0) * cosw - two
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def instrument_tone_sos(sr: int = SR) -> np.ndarray:
    """Body/presence tone of the clarinet: a broad lift around 0.9 kHz, lighter lows, a little air.

    The VSCO sustains are mellow, fundamental-heavy recordings; a real clarinet heard up close
    (and the Vulpius benchmark recording) carries much more energy from 0.5 to 3 kHz.  These
    filters are fixed, pitch-independent and applied to both renders (plain and expressive).
    """
    return np.vstack([
        _low_shelf_sos(320.0, 0.7, -2.0, sr),
        _peaking_sos(900.0, 0.65, 3.0, sr),
        _high_shelf_sos(3000.0, 0.7, 1.0, sr),
    ])


def _add_room_tone(out: np.ndarray, sr: int, rng: np.random.Generator, level_db: float = -66.0) -> None:
    """Very low, band-limited room noise so pauses are not digital silence (real recordings have air)."""
    noise = rng.normal(0.0, 1.0, (len(out), 2))
    sos = butter(2, [70.0, 5000.0], btype="bandpass", fs=sr, output="sos")
    noise = sosfilt(sos, noise, axis=0)
    rms = float(np.sqrt(np.mean(noise ** 2)))
    if rms > 1e-12:
        out += noise * (10.0 ** (level_db / 20.0) / rms)


def render_performance(perf: Performance, samples: SampleSet, sr: int = SR,
                       reverb_wet: float = 0.13,
                       seed: int | None = None) -> np.ndarray:
    """Render a Performance to stereo float audio (not yet loudness-normalized)."""
    rng = np.random.default_rng(seed if seed is not None else perf.params.seed + 991)
    tail = 1.8
    total = perf.duration + tail
    buf = np.zeros((int(total * sr), 2), dtype=np.float32)
    for pn in perf.notes:
        if pn.mode == "staccato":
            _render_staccato(pn, perf, samples, buf, rng, sr)
        else:
            _render_sustain(pn, perf, samples, buf, rng, sr)
    if perf.breaths:                      # plan_performance fills this only if StyleParams.breaths is on
        _add_breaths(buf, perf, sr, rng)

    sos_hp = butter(2, 45.0, btype="highpass", fs=sr, output="sos")
    dry = sosfilt(sos_hp, buf.astype(np.float64), axis=0)
    dry = sosfilt(instrument_tone_sos(sr), dry, axis=0)

    ir = make_room_ir(sr)
    wet_l = fftconvolve(dry[:, 0], ir[:, 0], mode="full")
    wet_r = fftconvolve(dry[:, 1], ir[:, 1], mode="full")
    wet = np.stack([wet_l, wet_r], axis=1)
    n_out = len(wet)
    out = np.zeros((n_out, 2), dtype=np.float64)
    out[: len(dry)] += dry
    out += reverb_wet * wet
    _add_room_tone(out, sr, rng)

    end_limit = int((perf.duration + 1.0) * sr)
    out = out[: min(len(out), end_limit)]
    fade_in = int(0.010 * sr)
    out[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    fade_out = int(min(len(out) - 1, 0.35 * sr))
    out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None] ** 2
    return out.astype(np.float32)
