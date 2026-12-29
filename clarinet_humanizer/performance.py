"""Expressive performance planner: turns a plain score into human timing, dynamics, articulation and pitch shaping."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from .score import Phrase, Score, ScoreNote

# Dynamic reference: dyn_db = 0 is forte (loudest sample layer); -5 is the flat mf reference.
DYN_MF = -5.0


@dataclass
class StyleParams:
    seed: int = 20261229
    # tempo flexibility
    tempo_rubato: float = 1.15         # global scale for rubato deviations (0 = none)
    micro_timing_ms: float = 8.5       # std-dev of random onset deviation
    agogic_peak_ms: float = 14.0       # lengthening of the melodic peak note
    agogic_long_ms: float = 8.0        # lengthening of other important notes
    # dynamics
    dyn_scale: float = 1.10            # scale phrase dynamic differences
    dyn_range_lo: float = -15.0
    dyn_range_hi: float = 0.4
    # pitch expression
    vibrato_scale: float = 0.50           # gentle classical-clarinet vibrato (straight tone with a hint of movement)
    intonation_scale: float = 1.30
    drift_cents: float = 2.2
    scoop_scale: float = 1.15                 # attack and slur-arrival scoops
    dyn_intonation_cents_per_db: float = 0.30 # louder notes sit slightly sharper
    vibrato_irregularity: float = 1.0         # slow frequency wobble of the vibrato
    # articulation
    tongue_gap_ms: float = 30.0
    legato_overlap_ms: float = 50.0           # equal-power crossfade between slurred notes
    staccato_fraction: float = 0.34           # staccato length as a part of the slot to the next note
    staccato_min_s: float = 0.055
    staccato_max_s: float = 0.09
    breath_min_gap_s: float = 0.30
    # phrasing
    phrase_gap_beats: float = 0.30
    rubato_keep: float = 1.0                  # rubato shape kept inside phrase bodies (0..1)
    # dynamics blending
    accent_scale: float = 0.45                # strength of the short accent bump on each note
    dyn_smooth_s: float = 0.09                # gaussian smoothing of the dynamic curve (s)
    note_swell_scale: float = 0.45            # messa di voce swell inside long notes
    drift_db: float = 0.10                    # slow random dynamic drift (dB)
    register_dyn_db_per_semitone: float = 0.45  # higher notes carry more: natural register loudness (dB/semitone, capped)
    final_swell_scale: float = 0.0            # opening swell on the final note
    final_morendo_db: float = 5.0             # total fade of the final note (dB)
    final_release_s: float = 0.30             # release fade of the final note (s)
    final_attack_scale: float = 0.5           # tongued attack transient on the final note
    # tone
    dyn_brightness: float = 0.52              # high-shelf tilt per dB above DYN_MF (0 = off)
    soft_brightness: float = 0.22             # high-shelf tilt per dB below DYN_MF (keeps soft notes light)
    ending_lighten_db: float = 1.5            # high-shelf lift across the final note as it fades
    phrase_end_lighten_db: float = 0.5        # smaller lift at the end of other phrase-final notes

    # breath noise (off by default: a listener picked out the synthesized breaths)
    breaths: bool = False                     # synth breath noise in phrase gaps
    breath_level_scale: float = 1.05          # level multiplier when breaths are on


@dataclass
class PerfNote:
    score_index: int
    pitch: int
    onset: float                    # nominal onset time on the humanized timeline (s)
    end: float                      # sounding end (s), before the release fade
    mode: str                       # 'tongued' | 'legato' | 'staccato'
    legato_from_prev: bool
    legato_to_next: bool
    next_pitch: int | None
    next_onset: float | None
    dyn_db: float                   # dynamic level at the expressive centre (dB rel. forte)
    attack_s: float
    release_s: float
    attack_layer_gain: float        # strength of stac attack transient added to tongued notes
    intonation_cents: float
    drift_cents: float
    drift_freq: float
    drift_phase: float
    vibrato_rate: float
    vibrato_depth: float            # peak pitch deviation in cents
    vibrato_delay: float
    vibrato_ramp: float
    vib_amp_db: float               # amplitude vibrato in dB
    glide_ms: float                 # legato glide-out duration
    glide_cents: float              # target offset relative to this note's own pitch curve
    is_peak: bool = False
    is_phrase_final: bool = False
    is_final: bool = False
    phrase_index: int = -1
    written_onset: float = 0.0      # original score onset (s) for the plain reference
    written_end: float = 0.0
    scoop_cents: float = 0.0        # attack scoop depth (cents, usually negative)
    scoop_s: float = 0.06           # time to settle from the scoop
    vibrato_fm: float = 0.0         # slow vibrato frequency wobble (radians of phase)
    vibrato_fm_rate: float = 0.6
    vibrato_fm_phase: float = 0.0

    @property
    def render_start(self) -> float:
        """Audio start time: legato notes start half an attack crossfade before their onset."""
        return self.onset - (0.5 * self.attack_s if self.legato_from_prev else 0.0)

    @property
    def render_end(self) -> float:
        """Audio end time: legato notes fade out for half a release after their end."""
        return self.end + (0.5 * self.release_s if self.legato_to_next else 0.0)


@dataclass
class Breath:
    start: float
    duration: float
    level: float                    # linear peak amplitude of the noise burst
    pan: float = 0.0
    center: float = 1200.0          # spectral centre of the breath noise (Hz)
    width: float = 0.70             # relative bandwidth around the centre


@dataclass
class Performance:
    score: Score
    notes: list[PerfNote]
    duration: float
    dyn_grid_t: np.ndarray
    dyn_grid_db: np.ndarray
    breaths: list[Breath]
    tempo_points: list[tuple[float, float]]
    params: StyleParams
    phrase_levels: list[tuple[float, float, float, float]] = field(default_factory=list)
    kind: str = "expressive"

    def dyn_db_at(self, t):
        return np.interp(t, self.dyn_grid_t, self.dyn_grid_db)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _eval_points(points: list[tuple[float, float]], xs) -> np.ndarray:
    # Points that share an x: the later one wins.  (A first phrase that starts at
    # beat 0 adds its start point at x=0 on top of the default (0.0, 1.0) point.)
    by_x: dict[float, float] = {}
    for a, b in points:
        by_x[float(a)] = float(b)
    pts = sorted(by_x.items())
    xs = np.asarray(xs, dtype=float)
    if not pts:
        return np.zeros_like(xs)
    if len(pts) == 1:
        return np.full_like(xs, pts[0][1])
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    if len(pts) == 2:
        return np.interp(xs, x, y)
    return PchipInterpolator(x, y, extrapolate=True)(xs)


def _written_beat_grid(score: Score, grid: np.ndarray) -> np.ndarray:
    """Cumulative written seconds at each beat in `grid`, honoring the score's tempo changes."""
    tempos = sorted(score.tempo_changes or [(0, 500000)])
    if tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))
    tb = np.array([t / float(score.ppq) for t, _ in tempos], dtype=float)
    sec_per_beat = np.array([us / 1e6 for _, us in tempos], dtype=float)   # us per quarter / 1e6
    cum = (np.concatenate([[0.0], np.cumsum(np.diff(tb) * sec_per_beat[:-1])])
           if len(tb) > 1 else np.array([0.0]))
    idx = np.clip(np.searchsorted(tb, grid, side="right") - 1, 0, len(tb) - 1)
    return cum[idx] + (np.asarray(grid, dtype=float) - tb[idx]) * sec_per_beat[idx]


@dataclass
class _TimeMap:
    grid: np.ndarray
    times: np.ndarray

    def __call__(self, beat):
        return np.interp(beat, self.grid, self.times)


def _build_time_map(score: Score, tempo_points: list[tuple[float, float]], total_beats: float,
                    params: StyleParams | None = None) -> _TimeMap:
    """Build beat -> seconds map.  Each phrase body keeps `params.rubato_keep` of the rubato
    shape while its end stays anchored to the nominal grid (with tiny intentional broadening),
    so timing never drifts.  Rests and phrase gaps keep the full rubato curve."""
    grid = np.arange(0.0, total_beats + 1.5, 0.002)
    mult = np.clip(_eval_points(tempo_points, grid), 0.35, 2.2)
    spb = 60.0 / score.bpm
    nominal = _written_beat_grid(score, grid)          # written seconds (honors tempo changes)
    dt = np.diff(nominal) / (0.5 * (mult[1:] + mult[:-1]))
    times = np.concatenate([[0.0], np.cumsum(dt)])

    def raw(b: float) -> float:
        return float(np.interp(b, grid, times))

    def nom(b: float) -> float:
        return float(np.interp(b, grid, nominal))

    phrases = score.phrases
    n = len(phrases)
    if n == 0:
        return _TimeMap(grid, times)
    # Normalize each phrase body (first onset .. last onset) to its nominal length,
    # with tiny intentional broadening for the climax and the final phrase.  The final
    # note and the rests keep the rubato curve, so phrase endings can breathe naturally.
    bodies: list[tuple[float, float, float]] = []
    rest_shifts: list[tuple[float, float]] = []
    gap_beats = max(0.0, params.phrase_gap_beats if params is not None else 0.0)
    keep = float(np.clip(params.rubato_keep if params is not None else 0.0, 0.0, 1.0))

    def local_spb(beat: float) -> float:
        """Written seconds per beat at `beat`, honoring later tempo changes."""
        cur = spb
        for tick, us in sorted(score.tempo_changes or []):
            if tick <= beat * score.ppq + 1e-9:
                cur = us / 1e6
            else:
                break
        return cur

    cum_gap = 0.0
    for k, ph in enumerate(phrases):
        pnotes = ph.notes(score)
        a, b = ph.start_beat, pnotes[-1].start_beat
        if b - a >= 0.05:
            scale = 1.0
            if n > 1 and ph.is_climax:
                scale = 1.002
            if n > 1 and k == n - 1:
                scale = 1.006
            bodies.append((a, b, scale))
        if k + 1 < n:
            cum_gap += gap_beats * local_spb(ph.end_beat)
            rest_shifts.append((ph.end_beat, cum_gap))

    def base(beat: float) -> float:
        t = 0.0
        cursor = 0.0
        for a, b, sc in bodies:
            if beat <= a:
                return t + (raw(beat) - raw(cursor))
            t += raw(a) - raw(cursor)
            if beat < b:
                lin_span = nom(b) - nom(a)
                lin_frac = (nom(beat) - nom(a)) / max(1e-9, lin_span)
                # keep part of the rubato shape inside the phrase while the phrase end
                # stays anchored to the nominal grid (so timing never drifts)
                shift = (raw(beat) - raw(a)) - lin_frac * (raw(b) - raw(a))
                return t + lin_frac * lin_span * sc + keep * shift
            t += (nom(b) - nom(a)) * sc
            cursor = b
        return t + (raw(beat) - raw(cursor))

    def remap(beat: float) -> float:
        shift = 0.0
        for b0, g in rest_shifts:
            if beat >= b0:
                shift = g
        return base(beat) + shift

    times2 = np.array([remap(float(b)) for b in grid])
    times2 = np.maximum.accumulate(times2)
    return _TimeMap(grid, times2)


# ---------------------------------------------------------------------------
# tempo
# ---------------------------------------------------------------------------

def _make_tempo_points(score: Score, params: StyleParams) -> list[tuple[float, float]]:
    phrases = score.phrases
    n = len(phrases)
    pts: list[tuple[float, float]] = [(0.0, 1.0)]
    for ph in phrases:
        notes = ph.notes(score)
        first, last = notes[0], notes[-1]
        peak = score.notes[ph.peak_note]
        b_peak = peak.start_beat + 0.50 * peak.dur_beats
        b_last = last.start_beat

        start_m, push_m, settle_m, rit_m = 0.985, 1.040, 0.975, 0.905
        if n == 1:
            start_m, push_m, settle_m, rit_m = 0.980, 1.035, 0.970, 0.890
        elif ph.is_climax:
            start_m, push_m, settle_m, rit_m = 0.990, 1.050, 0.980, 0.895
        if n > 1 and ph.index == n - 1:
            start_m, push_m, settle_m, rit_m = 0.970, 1.020, 0.960, 0.875

        # convert deviations into actual multipliers
        def dev(m):
            return 1.0 + (m - 1.0) * params.tempo_rubato

        b_push = max(first.start_beat + 0.30, min(b_peak, b_last - 0.22))
        b_settle = max(b_push + 0.18, b_last - 0.15)
        pts.append((max(0.0, first.start_beat - 0.18), dev(start_m)))
        pts.append((b_push, dev(push_m)))
        pts.append((min(b_settle, b_last - 0.02), dev(settle_m)))
        pts.append((b_last + 0.20 * last.dur_beats, dev(rit_m)))
        if n > 1 and ph.index == n - 1:
            pts.append((b_last + 0.55 * last.dur_beats, dev(rit_m * 0.94)))
            pts.append((b_last + last.dur_beats, dev(rit_m * 0.88)))
        else:
            pts.append((b_last + last.dur_beats, dev(rit_m * 0.95)))
        if ph.index + 1 < n:
            nxt_start = phrases[ph.index + 1].notes(score)[0].start_beat
            pts.append((max(last.end_beat + 0.05, nxt_start - 0.05), dev(1.0)))
    pts.append((score.notes[-1].end_beat + 0.4, dev(0.82)))
    return pts


# ---------------------------------------------------------------------------
# phrase dynamics
# ---------------------------------------------------------------------------

def _phrase_levels(score: Score, dyn_scale: float = 1.0) -> list[tuple[float, float, float, float]]:
    """Return per phrase (peak_db, start_db, end_db, cadence_taper_db)."""
    phrases = score.phrases
    n = len(phrases)
    med_pitch = float(np.median([nt.pitch for nt in score.notes]))
    out = []
    for ph in phrases:
        if n == 1:
            strength = 0.78
        else:
            # phrases lead upward to the climax, then relax; the final phrase is a softer echo
            strength = 0.46 + 0.055 * ph.index
            strength += 0.05 * (ph.max_pitch - med_pitch) / 2.0
            if ph.is_climax:
                # A full climax lift only when the phrase's top pitch is not already reached by
                # another phrase; a repeated phrase that revisits the same top note gets a small lift.
                shared_top = any(q.max_pitch >= ph.max_pitch for q in phrases if q.index != ph.index)
                strength += 0.06 if shared_top else 0.24
            elif ph.index == n - 1:
                # a closing phrase that is not the climax relaxes into a softer echo
                strength = min(strength, 0.58) - (0.14 if n >= 3 else 0.06)
        strength = float(np.clip(strength, 0.38, 1.05))
        peak_db = -8.5 + 7.5 * strength
        peak_db = DYN_MF + (peak_db - DYN_MF) * float(dyn_scale)
        start_db = peak_db - 2.2 - (0.5 if ph.index == 0 and n > 1 else 0.0)
        end_db = peak_db - 3.0
        taper = 1.6 + (0.5 if ph.is_climax and n > 1 else 0.0)
        if n > 1 and ph.index == n - 1:
            taper = 2.4
        out.append((peak_db, start_db, end_db, taper))
    return out


# ---------------------------------------------------------------------------
# articulation planner
# ---------------------------------------------------------------------------

def _short_step_pair(prev: ScoreNote, nt: ScoreNote) -> bool:
    """True for a short step that follows a short or dotted note: a slurred pair."""
    if prev.dur_beats > 0.75 or nt.dur_beats > 0.60:
        return False
    if abs(nt.start_beat - prev.end_beat) > 0.12:
        return False                      # a rest or a big gap: cannot slur across it
    frac = nt.start_beat - float(np.floor(nt.start_beat))
    if frac < 0.08 or frac > 0.92:
        return False                      # the second note lands on a beat: give it a fresh tongue
    return True


def _plan_articulation(score: Score) -> tuple[list[str], list[bool]]:
    """Return (mode per note, legato_to_next per note).

    A MIDI score carries no slurs, so most notes are lightly tongued (the natural clarinet
    default).  Only short stepwise notes that fall inside a beat group are slurred as a small
    pair or group; repeated notes, leaps, downbeats and long notes are always tongued.
    """
    bar_beats = score.bar_beats
    n_notes = len(score.notes)
    modes = ["tongued"] * n_notes
    for ph in score.phrases:
        idxs = ph.note_indices
        for k, i in enumerate(idxs):
            nt = score.notes[i]
            short = nt.dur_beats <= 0.16 or nt.dur_sec <= 0.095
            if k == 0:
                modes[i] = "staccato" if short else "tongued"
                continue
            prev = score.notes[idxs[k - 1]]
            bib = nt.start_beat % bar_beats
            interval = nt.pitch - prev.pitch
            is_downbeat = min(bib, bar_beats - bib) < 0.06
            if short:
                modes[i] = "staccato"
            elif modes[idxs[k - 1]] == "staccato":
                modes[i] = "tongued"
            elif interval == 0:
                modes[i] = "tongued"
            elif abs(interval) >= 5:
                modes[i] = "tongued"
            elif is_downbeat:
                modes[i] = "tongued"
            elif abs(interval) <= 2 and _short_step_pair(prev, nt):
                modes[i] = "legato"
            else:
                modes[i] = "tongued"
    legato_to_next = [False] * n_notes
    for ph in score.phrases:
        idxs = ph.note_indices
        for k in range(len(idxs) - 1):
            i, j = idxs[k], idxs[k + 1]
            legato_to_next[i] = modes[j] == "legato"
    return modes, legato_to_next


# ---------------------------------------------------------------------------
# main planner
# ---------------------------------------------------------------------------

def plan_performance(score: Score, params: StyleParams | None = None) -> Performance:
    params = params or StyleParams()
    rng = np.random.default_rng(params.seed)
    notes = score.notes
    n_notes = len(notes)
    bar_beats = score.bar_beats
    phrases = score.phrases
    n_phrases = len(phrases)

    tempo_points = _make_tempo_points(score, params)
    total_beats = score.total_beats + 0.8
    tmap = _build_time_map(score, tempo_points, total_beats, params)

    modes, legato_to_next = _plan_articulation(score)
    levels = _phrase_levels(score, params.dyn_scale)

    # --- per-note timing features -----------------------------------------
    delays = np.zeros(n_notes)       # seconds added to grid time
    elong_next = np.zeros(n_notes)   # extra delay pushed onto the following note
    is_stacc = np.array([m == "staccato" for m in modes])

    for ph in phrases:
        idxs = ph.note_indices
        for k, i in enumerate(idxs):
            nt = notes[i]
            bib = nt.start_beat % bar_beats
            frac = nt.start_beat - np.floor(nt.start_beat)
            sub = min(abs(frac - 0.0), abs(frac - 0.333), abs(frac - 0.667), abs(frac - 0.5))
            prev = notes[idxs[k - 1]] if k > 0 else None
            nxt = notes[idxs[k + 1]] if k + 1 < len(idxs) else None
            interval = nt.pitch - prev.pitch if prev is not None else 0
            is_peak = i == ph.peak_note
            is_final_note = k == len(idxs) - 1

            d = 0.0
            # metric weight
            on_beat = abs(bib - round(bib)) < 0.08
            if is_stacc[i]:
                d -= 0.004
            elif on_beat:
                if abs(bib) < 0.08 or abs(bib - bar_beats) < 0.08:
                    d += 0.006            # downbeat
                elif abs(bib % 2.0) < 0.08:
                    d += 0.004            # strong beat
                else:
                    d += 0.002
            elif sub < 0.06 and abs(frac - 0.667) < 0.06:
                d += 0.005                # triplet upbeat (lilt)
            elif sub < 0.06:
                d -= 0.002
            # melodic shape
            if is_peak and not is_stacc[i]:
                d += 0.008
            if interval >= 3 and not is_stacc[i]:
                d += 0.005
            if prev is not None and interval == 0:
                d -= 0.004
            d += float(np.clip(rng.normal(0.0, params.micro_timing_ms / 1000.0), -0.024, 0.024))
            d = float(np.clip(d, -0.03, 0.035))
            delays[i] = d

            # agogic lengthening: delay the next onset a little after important notes
            if nxt is not None and not is_stacc[i]:
                if is_peak:
                    elong_next[i] = params.agogic_peak_ms / 1000.0
                elif is_final_note and not (ph.index == n_phrases - 1):
                    elong_next[i] = 0.010
                elif nt.dur_beats >= 1.25:
                    elong_next[i] = params.agogic_long_ms / 1000.0 * 0.8
                elif k == len(idxs) - 2 and abs(nt.pitch - nxt.pitch) <= 2:
                    elong_next[i] = 0.004

    # apply delays (and pass elongation to the next note)
    grid_t = np.array([float(tmap(nt.start_beat)) for nt in notes])
    onsets = grid_t + delays
    for i in range(n_notes - 1):
        onsets[i + 1] += elong_next[i]
    # keep a minimum physical spacing between consecutive onsets
    for i in range(1, n_notes):
        min_gap = 0.06 if is_stacc[i] else 0.11
        if onsets[i] - onsets[i - 1] < min_gap:
            onsets[i] = onsets[i - 1] + min_gap
    onsets[0] = max(0.0, onsets[0])   # the first note cannot start before the file

    # --- offsets, articulation envelopes ----------------------------------
    phrase_of_note = np.zeros(n_notes, dtype=int)
    for ph in phrases:
        for i in ph.note_indices:
            phrase_of_note[i] = ph.index
    phrase_first = {ph.index: ph.note_indices[0] for ph in phrases}
    phrase_last = {ph.index: ph.note_indices[-1] for ph in phrases}

    perf_notes: list[PerfNote] = []
    for i, nt in enumerate(notes):
        ph = phrases[phrase_of_note[i]]
        mode = modes[i]
        k = nt.idx_in_phrase
        is_last_in_phrase = i == phrase_last[ph.index]
        is_final = i == n_notes - 1
        is_peak = i == ph.peak_note
        has_next_in_phrase = not is_last_in_phrase
        next_onset = float(onsets[i + 1]) if i + 1 < n_notes else None

        # --- sounding end ---------------------------------------------------
        if mode == "staccato":
            slot = (next_onset - onsets[i]) if next_onset is not None else 0.25
            dur = float(np.clip(params.staccato_fraction * slot, params.staccato_min_s, params.staccato_max_s))
            end = onsets[i] + dur
            rel = min(0.028, 0.45 * dur)
        elif has_next_in_phrase and legato_to_next[i]:
            end = next_onset
            rel = params.legato_overlap_ms / 1000.0
        elif has_next_in_phrase:
            gap = params.tongue_gap_ms / 1000.0 * float(rng.uniform(0.82, 1.18))
            if mode == "tongued" and notes[i + 1].dur_beats >= 1.25:
                gap *= 0.9
            end = next_onset - gap
            rel = 0.045
        else:
            # phrase-final note
            written_dur = float(tmap(nt.start_beat + nt.dur_beats) - tmap(nt.start_beat))
            if is_final:
                end = onsets[i] + written_dur * 1.0
                rel = float(params.final_release_s)
            else:
                end = onsets[i] + written_dur * float(rng.uniform(0.95, 1.0))
                rel = 0.075
                if i + 1 < n_notes:
                    # leave breathing room before the next phrase
                    end = min(end, float(onsets[i + 1]) - params.breath_min_gap_s)
            end = max(end, onsets[i] + 0.10)

        # --- attack / release shape ----------------------------------------
        if mode == "staccato":
            attack_s = 0.006
            attack_gain = 0.0
        elif mode == "legato":
            attack_s = 0.055
            attack_gain = 0.0
        else:
            attack_s = 0.018
            attack_gain = 0.50

        perf_notes.append(PerfNote(
            score_index=i, pitch=nt.pitch, onset=float(onsets[i]), end=float(end), mode=mode,
            legato_from_prev=(mode == "legato"),
            legato_to_next=bool(legato_to_next[i]),
            next_pitch=int(notes[i + 1].pitch) if (has_next_in_phrase and legato_to_next[i]) else None,
            next_onset=float(next_onset) if (has_next_in_phrase and legato_to_next[i]) else None,
            dyn_db=DYN_MF, attack_s=attack_s, release_s=rel, attack_layer_gain=attack_gain,
            intonation_cents=0.0, drift_cents=0.0, drift_freq=0.6, drift_phase=0.0,
            vibrato_rate=5.0, vibrato_depth=0.0, vibrato_delay=0.2, vibrato_ramp=0.28,
            vib_amp_db=0.0, glide_ms=0.0, glide_cents=0.0,
            is_peak=is_peak, is_phrase_final=is_last_in_phrase, is_final=is_final,
            phrase_index=ph.index, written_onset=nt.start_sec, written_end=nt.end_sec,
        ))

    duration = max(n.render_end for n in perf_notes)

    # --- dynamic curve -----------------------------------------------------
    dt = 0.0025
    tgrid = np.arange(0.0, duration + 0.75, dt)
    base_db = np.zeros_like(tgrid)
    # phrase-based base envelope
    first_onset = perf_notes[0].onset
    base_db[tgrid < first_onset] = levels[0][1]
    for p_i, ph in enumerate(phrases):
        peak_db, start_db, end_db, taper = levels[p_i]
        pns = [perf_notes[i] for i in ph.note_indices]
        t_first = pns[0].onset
        peak_idx = ph.note_indices.index(ph.peak_note)
        t_peak = pns[peak_idx].onset + 0.45 * (pns[peak_idx].end - pns[peak_idx].onset)
        # keep the peak strictly between start and last onset
        t_last = pns[-1].onset
        t_peak = float(np.clip(t_peak, t_first + 0.05, max(t_first + 0.06, t_last - 0.02)))
        xs = [t_first, t_peak, t_last]
        ys = [start_db, peak_db, end_db]
        if t_last - t_first < 0.12:
            curve = np.interp(tgrid, xs, ys)
        else:
            curve = PchipInterpolator(xs, ys, extrapolate=True)(tgrid)
        mask_inside = (tgrid >= t_first) & (tgrid <= t_last)
        base_db[mask_inside] = curve[mask_inside]
        # after the last onset until the next phrase starts (or the end): hold then ease
        nxt_t = perf_notes[phrase_first[phrases[p_i + 1].index]].onset if p_i + 1 < n_phrases else tgrid[-1] + 1.0
        nxt_start_db = levels[p_i + 1][1] if p_i + 1 < n_phrases else end_db
        after = (tgrid > t_last) & (tgrid < nxt_t)
        if after.any():
            tt = tgrid[after]
            u = _smoothstep((tt - t_last) / max(1e-3, (nxt_t - t_last)))
            base_db[after] = end_db + (nxt_start_db - end_db) * u
        if p_i + 1 >= n_phrases:
            tail = tgrid >= t_last
            base_db[tail] = np.where(tgrid[tail] > t_last, end_db, base_db[tail])
    # if phrases share boundaries with rests, ensure continuity in rests
    dyn = base_db.copy()

    # --- note accents (smooth bumps centered on each note) -----------------
    med_pitch = float(np.median([nt.pitch for nt in notes]))
    for i, pn in enumerate(perf_notes):
        nt = notes[i]
        ph = phrases[pn.phrase_index]
        bib = nt.start_beat % bar_beats
        frac = nt.start_beat - np.floor(nt.start_beat)
        on_beat = abs(bib - round(bib)) < 0.08
        acc = 0.0
        if abs(bib) < 0.08 or abs(bib - bar_beats) < 0.08:
            acc += 0.45
        elif on_beat and abs(bib % 2.0) < 0.08:
            acc += 0.28
        elif on_beat:
            acc += 0.12
        elif abs(frac - 0.667) < 0.07 or abs(frac - 0.333) < 0.07:
            acc -= 0.40
        else:
            acc -= 0.25
        acc += float(np.clip(0.07 * (nt.pitch - ph.mean_pitch), -0.55, 0.55))
        if pn.is_peak:
            acc += 0.45
        if pn.is_phrase_final:
            acc -= 0.35
        if pn.mode == "staccato":
            acc -= 0.75
        if i > 0:
            interval = nt.pitch - notes[i - 1].pitch
            if interval >= 4:
                acc += 0.35
            elif interval <= -4:
                acc -= 0.10
            elif interval == 0:
                acc -= 0.30
            if score.scale_degree(nt.pitch) == 11 and score.mode == "major" and i + 1 < n_notes and notes[i + 1].pitch - nt.pitch == 1:
                acc += 0.22
        acc += float(rng.normal(0.0, 0.22))
        acc = float(np.clip(acc, -1.6, 1.5)) * float(params.accent_scale)
        pn.dyn_db = acc  # temporarily stash accent

        center = pn.onset + 0.50 * (pn.end - pn.onset)
        half = float(np.clip(0.62 * (pn.end - pn.onset), 0.055, 0.42))
        lo = np.searchsorted(tgrid, center - half)
        hi = np.searchsorted(tgrid, center + half)
        if hi > lo:
            tt = tgrid[lo:hi]
            bump = 0.5 * (1.0 + np.cos(np.pi * (tt - center) / half))
            dyn[lo:hi] += acc * bump
            # natural register loudness: notes above the piece's median pitch carry more,
            # notes below it sit back (a physical clarinet trait, independent of accents)
            reg = float(np.clip(params.register_dyn_db_per_semitone * (nt.pitch - med_pitch), -3.5, 3.5))
            if abs(reg) > 1e-6:
                dyn[lo:hi] += reg * bump

    # --- long-note shapes (messa di voce / phrase endings / final morendo) --
    for i, pn in enumerate(perf_notes):
        if pn.mode == "staccato":
            continue
        span = max(0.05, pn.end - pn.onset)
        lo = np.searchsorted(tgrid, pn.onset)
        if pn.is_final:
            # morendo across the note, held through the release tail to the end of the grid:
            # the smoothed curve falls all the way and never bends back up
            t_hold = min(float(tgrid[-1]), pn.end + float(pn.release_s))
            hi = np.searchsorted(tgrid, t_hold)
            if hi <= lo:
                continue
            u = (tgrid[lo:hi] - pn.onset) / max(0.05, t_hold - pn.onset)
            shape = params.final_swell_scale * np.sin(np.pi * np.clip(u / 0.50, 0.0, 1.0))
            shape -= params.final_morendo_db * _smoothstep((u - 0.16) / 0.84)
            dyn[lo:hi] += shape
            dyn[hi:] += shape[-1]
            continue
        if span < 0.50:
            continue
        hi = np.searchsorted(tgrid, min(pn.end, tgrid[-1]))
        if hi <= lo:
            continue
        u = (tgrid[lo:hi] - pn.onset) / span
        if pn.is_phrase_final:
            taper = levels[pn.phrase_index][3]
            shape = 0.35 * params.note_swell_scale * np.sin(np.pi * np.clip(u / 0.45, 0.0, 1.0))
            shape -= taper * _smoothstep((u - 0.42) / 0.58)
        else:
            swell = 0.45 + 0.35 * min(1.0, (span - 0.5) / 1.5) + (0.35 if pn.is_peak else 0.0)
            shape = params.note_swell_scale * swell * np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 1.4
        dyn[lo:hi] += shape

    # --- slow random dynamic drift ----------------------------------------
    n_ctrl = int(tgrid[-1] * 20) + 2
    w = rng.normal(0.0, 1.0, n_ctrl)
    kernel = np.exp(-0.5 * (np.linspace(-2.0, 2.0, 9) ** 2))
    kernel /= kernel.sum()
    w = np.convolve(w, kernel, mode="same")
    w /= max(1e-6, w.std())
    drift = np.interp(tgrid, np.arange(n_ctrl) / 20.0, w) * float(params.drift_db)
    dyn += drift

    # blend the dynamics smoothly across note boundaries (gaussian in time)
    if params.dyn_smooth_s > 0:
        sig_f = float(params.dyn_smooth_s) / dt
        half = int(np.ceil(3.0 * sig_f))
        kx = np.arange(-half, half + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (kx / sig_f) ** 2)
        kern /= kern.sum()
        dyn = np.convolve(np.pad(dyn, half, mode="edge"), kern, mode="valid")

    dyn = np.clip(dyn, params.dyn_range_lo, params.dyn_range_hi)
    dyn = np.asarray(dyn, dtype=np.float64)

    # store dynamics at note centres (replacing accent stash)
    for pn in perf_notes:
        center = pn.onset + 0.50 * (pn.end - pn.onset)
        pn.dyn_db = float(np.interp(center, tgrid, dyn))

    # --- pitch expression, vibrato, attack/release refinement --------------
    for i, pn in enumerate(perf_notes):
        nt = notes[i]
        ph = phrases[pn.phrase_index]
        # expressive intonation
        inton = float(rng.normal(0.0, 2.4))
        deg = score.scale_degree(nt.pitch)
        if score.mode == "major" and deg == 11:
            if i + 1 < n_notes and notes[i + 1].pitch - nt.pitch == 1 and phrase_of_note[i + 1] == pn.phrase_index:
                inton += 5.5
            else:
                inton += 2.0
        if nt.pitch >= 72:
            inton += 1.5
        if pn.is_phrase_final:
            inton += 1.0 if ph.cadence == "dominant" else -1.0
        pn.intonation_cents = (inton + params.dyn_intonation_cents_per_db * (pn.dyn_db - DYN_MF)) * params.intonation_scale
        if pn.mode == "tongued":
            # short attack scoop: tongued notes ease up into pitch (deeper on leaps and high notes)
            prev_pitch = notes[i - 1].pitch if (i > 0 and phrase_of_note[i - 1] == pn.phrase_index) else None
            base = 4.0
            if prev_pitch is not None and nt.pitch - prev_pitch >= 2:
                base += 1.5 * (nt.pitch - prev_pitch)
            if nt.pitch >= 70:
                base += 1.5
            if pn.is_peak:
                base += 2.0
            pn.scoop_cents = -float(np.clip(base * rng.uniform(0.7, 1.3), 2.0, 16.0)) * params.scoop_scale
            pn.scoop_s = float(rng.uniform(0.045, 0.085))
        elif pn.mode == "legato" and pn.legato_from_prev and i > 0:
            # slurred arrival: start a little on the side of the previous pitch and settle
            step = nt.pitch - notes[i - 1].pitch
            if step != 0:
                depth = float(np.clip(4.0 + 9.0 * abs(step), 6.0, 32.0)) * rng.uniform(0.75, 1.2)
                pn.scoop_cents = (-depth if step > 0 else depth) * params.scoop_scale
                pn.scoop_s = float(rng.uniform(0.055, 0.085))

        pn.drift_cents = float(rng.uniform(1.4, 2.8)) * (params.drift_cents / 2.2)
        pn.drift_freq = float(rng.uniform(0.45, 0.9))
        pn.drift_phase = float(rng.uniform(0, 2 * np.pi))

        # vibrato (classical clarinet: gentle, on sustained notes only)
        span = pn.end - pn.onset
        depth = 0.0
        if pn.mode != "staccato" and span >= 0.55 and nt.dur_beats >= 0.45:
            depth = 3.2 + 2.0 * min(1.0, (span - 0.55) / 1.2)
            if pn.is_peak:
                depth += 1.2
            if ph.is_climax:
                depth += 0.7
            if pn.is_final:
                depth += 1.5
            loud = np.clip((pn.dyn_db + 10.0) / 8.0, 0.0, 1.0)
            depth *= 0.65 + 0.35 * loud
            depth *= params.vibrato_scale
            pn.vibrato_rate = 4.70 if pn.is_final else float(rng.uniform(4.75, 5.30))
            pn.vibrato_delay = float(rng.uniform(0.15, 0.23))
            pn.vibrato_ramp = 0.28
            pn.vib_amp_db = (0.05 + 0.020 * depth) * (1.0 if params.dyn_scale > 0 else 0.0)
        pn.vibrato_depth = float(depth)
        if depth > 0.0:
            pn.vibrato_fm = float(rng.uniform(0.10, 0.45)) * params.vibrato_irregularity
            pn.vibrato_fm_rate = float(rng.uniform(0.35, 0.80))
            pn.vibrato_fm_phase = float(rng.uniform(0.0, 2.0 * np.pi))

        # legato glide out: ease partway toward the next pitch while the crossfade runs
        # (never all the way: the two notes must not land on the same pitch and cancel)
        if pn.legato_to_next and pn.next_pitch is not None:
            interval = pn.next_pitch - pn.pitch
            pn.glide_ms = float(np.clip(18.0 + 2.5 * abs(interval), 20.0, 36.0))
            nxt_note = perf_notes[i + 1]
            full = (pn.next_pitch - pn.pitch) * 100.0 + nxt_note.intonation_cents - pn.intonation_cents
            pn.glide_cents = float(np.clip(0.22 * full, -45.0, 45.0))

    # --- refine dynamics-dependent attack/release --------------------------
    for pn in perf_notes:
        loud = float(np.clip((pn.dyn_db - params.dyn_range_lo) / (params.dyn_range_hi - params.dyn_range_lo), 0.0, 1.0))
        if pn.mode == "tongued":
            pn.attack_s = 0.046 - 0.014 * loud          # 46 ms (soft) .. 32 ms (loud): a soft, round tongue
            pn.attack_layer_gain = (0.18 + 0.22 * loud) * (1.0 if params.dyn_scale > 0 else 0.0)
        elif pn.mode == "legato":
            # the incoming attack and the previous note's release use the same crossfade
            pn.attack_s = params.legato_overlap_ms / 1000.0
            pn.attack_layer_gain = 0.0
        elif pn.mode == "staccato":
            pn.attack_s = 0.005
            pn.attack_layer_gain = 0.0
        if pn.is_final:
            if pn.mode != "staccato":
                # long notes get the soft final release, clamped to the note span; a staccato
                # final note keeps its own short release (its buffer is shorter than 0.30 s)
                span = max(0.02, pn.end - pn.onset)
                pn.release_s = min(float(params.final_release_s), 0.6 * span)
            pn.attack_layer_gain *= float(params.final_attack_scale)
            if pn.mode == "tongued":
                pn.attack_s = max(pn.attack_s, 0.042)

    # --- breaths between phrases (opt-in; off by default) ------------------
    breaths: list[Breath] = []
    if params.breaths:
        for p_i in range(n_phrases - 1):
            prev_last = phrase_last[phrases[p_i].index]
            next_first = phrase_first[phrases[p_i + 1].index]
            t_prev_end = perf_notes[prev_last].render_end
            t_next_start = perf_notes[next_first].onset
            gap = t_next_start - t_prev_end
            if gap >= 0.22:
                want = float(rng.uniform(0.20, 0.36))
                if phrases[p_i + 1].is_climax:
                    want += 0.03            # a deeper breath before the climax phrase
                dur = float(np.clip(want, 0.14, max(0.14, min(0.46, gap - 0.16))))
                lead = float(rng.uniform(0.05, min(0.16, max(0.05, gap * 0.20))))
                start = float(np.clip(t_next_start - dur - lead, t_prev_end + 0.05, t_next_start - 0.04 - dur))
                level = float(rng.uniform(0.0065, 0.0110)) * (0.9 + 0.25 * rng.random()) * params.breath_level_scale
                breaths.append(Breath(
                    start=start, duration=dur, level=level, pan=float(rng.uniform(-0.25, 0.25)),
                    center=float(rng.uniform(850.0, 1550.0)), width=float(rng.uniform(0.55, 0.85)),
                ))

    return Performance(
        score=score, notes=perf_notes, duration=float(duration),
        dyn_grid_t=tgrid, dyn_grid_db=dyn, breaths=breaths,
        tempo_points=tempo_points, params=params, phrase_levels=levels, kind="expressive",
    )


def plan_plain(score: Score, params: StyleParams | None = None) -> Performance:
    """Mechanical reference: written timing, constant dynamics, all notes tongued, no shaping."""
    params = params or StyleParams()
    notes = score.notes
    perf_notes: list[PerfNote] = []
    for i, nt in enumerate(notes):
        onset = nt.start_sec
        end = nt.end_sec
        if i + 1 < len(notes):
            end = min(end, notes[i + 1].start_sec - 0.015)
        end = max(end, onset + 0.04)
        perf_notes.append(PerfNote(
            score_index=i, pitch=nt.pitch, onset=float(onset), end=float(end), mode="tongued",
            legato_from_prev=False, legato_to_next=False, next_pitch=None, next_onset=None,
            dyn_db=DYN_MF, attack_s=0.024, release_s=0.045, attack_layer_gain=0.32,
            intonation_cents=0.0, drift_cents=0.0, drift_freq=0.6, drift_phase=0.0,
            vibrato_rate=5.0, vibrato_depth=0.0, vibrato_delay=0.2, vibrato_ramp=0.25,
            vib_amp_db=0.0, glide_ms=0.0, glide_cents=0.0,
            is_peak=False, is_phrase_final=False, is_final=(i == len(notes) - 1),
            phrase_index=nt.phrase, written_onset=nt.start_sec, written_end=nt.end_sec,
        ))
    duration = max(n.render_end for n in perf_notes)
    tgrid = np.arange(0.0, duration + 0.75, 0.0025)
    dyn = np.full_like(tgrid, DYN_MF)
    return Performance(
        score=score, notes=perf_notes, duration=float(duration),
        dyn_grid_t=tgrid, dyn_grid_db=dyn, breaths=[], tempo_points=[(0.0, 1.0)],
        params=params, phrase_levels=[], kind="plain",
    )
