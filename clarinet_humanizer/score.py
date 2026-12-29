"""Score analysis: parse a solo clarinet MIDI into notes, key, meter and phrases."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mido
import numpy as np

# Key signature name (mido meta key_signature) -> sharps (+) / flats (-)
_KEY_TO_SF: dict[str, int] = {}
_MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_MINOR_NAMES = ["Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"]
# spelling of the mido key names for all 15 key signatures
_SF_TO_MAJOR = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
_SF_TO_MINOR = {
    -7: "Abm", -6: "Ebm", -5: "Bbm", -4: "Fm", -3: "Cm", -2: "Gm", -1: "Dm",
    0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
}
for _sf in range(-7, 8):
    _KEY_TO_SF[_SF_TO_MAJOR[_sf].lower()] = _sf
    _KEY_TO_SF[_SF_TO_MINOR[_sf].lower()] = _sf

_KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def pitch_name(midi: float) -> str:
    m = int(round(midi))
    return f"{_PC_NAMES[m % 12]}{m // 12 - 1}"


@dataclass
class ScoreNote:
    index: int
    pitch: int
    velocity: int
    start_tick: int
    end_tick: int
    start_beat: float
    end_beat: float
    start_sec: float
    end_sec: float
    program: int = 71
    phrase: int = -1
    idx_in_phrase: int = 0
    bar_index: int = 0
    beat_in_bar: float = 0.0

    @property
    def dur_beats(self) -> float:
        return self.end_beat - self.start_beat

    @property
    def dur_sec(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def end_beat_nominal(self) -> float:
        return self.end_beat


@dataclass
class Phrase:
    index: int
    note_indices: list[int]
    start_beat: float
    end_beat: float
    peak_note: int                 # index into score.notes
    cadence: str                   # 'tonic' | 'dominant' | 'other'
    is_climax: bool = False
    max_pitch: int = 0
    min_pitch: int = 0
    mean_pitch: float = 0.0

    def notes(self, score: "Score") -> list[ScoreNote]:
        return [score.notes[i] for i in self.note_indices]


@dataclass
class Score:
    path: str
    track_name: str
    program: int
    bpm: float
    ppq: int
    time_sig: tuple[int, int]
    key_sig_sf: int | None
    key_sig_minor: bool
    tonic: int                     # pitch class 0-11
    mode: str                      # 'major' | 'minor'
    notes: list[ScoreNote]
    phrases: list[Phrase] = field(default_factory=list)
    tempo_changes: list[tuple[int, int]] = field(default_factory=list)  # (tick, microseconds/beat)

    @property
    def total_beats(self) -> float:
        return max(n.end_beat for n in self.notes)

    @property
    def last_onset_beat(self) -> float:
        return self.notes[-1].start_beat

    def scale_degree(self, midi: int) -> int:
        """Diatonic scale degree 0..11 relative to tonic (0=tonic, 11=leading tone in major)."""
        return (midi - self.tonic) % 12

    @property
    def bar_beats(self) -> float:
        num, den = self.time_sig
        return num * 4.0 / den


def _key_name_to_sf(name: str) -> int | None:
    if not name:
        return None
    key = name.strip().lower().replace("♭", "b").replace("♯", "#")
    return _KEY_TO_SF.get(key)


def _collect_track(track: mido.MidiTrack, ppq: int) -> dict:
    """Collect notes and metadata from one MIDI track (absolute ticks)."""
    tick = 0
    name = ""
    program = None
    tempos: list[tuple[int, int]] = []
    time_sig = None
    key_name = None
    open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    raw_notes: list[tuple[int, int, int, int, int]] = []  # start, end, pitch, vel, channel
    for msg in track:
        tick += msg.time
        if msg.is_meta:
            if msg.type == "track_name":
                name = msg.name
            elif msg.type == "set_tempo":
                tempos.append((tick, msg.tempo))
            elif msg.type == "time_signature":
                time_sig = (msg.numerator, msg.denominator)
            elif msg.type == "key_signature":
                key_name = msg.key
        elif msg.type == "program_change":
            program = msg.program
        elif msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if open_notes.get(key):
                start, vel = open_notes[key].pop(0)
                if tick > start:
                    raw_notes.append((start, tick, msg.note, vel, msg.channel))
    # Close any hanging notes at the last tick
    for (ch, pitch), lst in open_notes.items():
        for start, vel in lst:
            raw_notes.append((start, max(tick, start + ppq // 16), pitch, vel, ch))
    raw_notes.sort(key=lambda n: (n[0], n[2]))
    return {
        "name": name, "program": program, "tempos": tempos, "time_sig": time_sig,
        "key_name": key_name, "notes": raw_notes,
    }


def _tick_to_sec_map(tempos: list[tuple[int, int]], ppq: int):
    """Return f(tick)->seconds using a tempo map; tempos sorted, first event assumed at/before tick 0."""
    if not tempos:
        tempos = [(0, 500000)]
    tempos = sorted(tempos)
    if tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))

    def tick_to_sec(tick: float) -> float:
        sec = 0.0
        for i, (t0, us) in enumerate(tempos):
            if tick <= t0:
                break
            t1 = tempos[i + 1][0] if i + 1 < len(tempos) else tick
            span = min(tick, t1) - t0
            sec += span * us / 1e6 / ppq
            if tick <= t1:
                break
        return sec

    return tick_to_sec


def _infer_key(notes: list[ScoreNote], key_sig_sf: int | None, final_pc: int) -> tuple[int, int, str]:
    """Return (sf, tonic_pc, mode). Uses MIDI key signature when present, plus final note / Krumhansl."""
    weights = np.zeros(12)
    for n in notes:
        weights[n.pitch % 12] += max(0.25, n.dur_beats)

    def corr(profile: np.ndarray, tonic: int) -> float:
        prof = np.roll(profile, tonic)
        if weights.std() < 1e-9 or prof.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(weights, prof)[0, 1])

    best_all = None
    for tonic in range(12):
        for mode, prof in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
            c = corr(prof, tonic)
            if best_all is None or c > best_all[0]:
                best_all = (c, tonic, mode)

    if key_sig_sf is not None:
        sf = key_sig_sf
        major_tonic = (7 * sf) % 12
        minor_tonic = (major_tonic + 9) % 12
        if final_pc == minor_tonic and final_pc != major_tonic:
            mode = "minor"
        elif final_pc == major_tonic:
            mode = "major"
        else:
            mode = "minor" if corr(_KRUMHANSL_MINOR, minor_tonic) > corr(_KRUMHANSL_MAJOR, major_tonic) + 0.02 else "major"
        return sf, (minor_tonic if mode == "minor" else major_tonic), mode

    _, tonic, mode = best_all
    # convert tonic to a plausible key signature
    major_tonic = tonic if mode == "major" else (tonic + 3) % 12
    sf = ((major_tonic * 7) % 12)
    if sf > 6:
        sf -= 12
    return sf, tonic, mode


def load_score(path: str | Path, track_index: int | None = None) -> Score:
    """Load a (solo clarinet) MIDI file and analyse its phrases. Picks the clarinet track or the busiest track."""
    path = Path(path)
    mid = mido.MidiFile(str(path))
    ppq = mid.ticks_per_beat
    tracks = [_collect_track(tr, ppq) for tr in mid.tracks]

    def has_notes(tr: dict) -> bool:
        return len(tr["notes"]) > 0

    if track_index is not None:
        chosen = tracks[track_index]
    else:
        note_tracks = [t for t in tracks if has_notes(t)]
        if not note_tracks:
            raise ValueError(f"No notes found in {path}")
        clarinets = [t for t in note_tracks if t["program"] == 71]
        if clarinets:
            chosen = max(clarinets, key=lambda t: len(t["notes"]))
        else:
            chosen = max(note_tracks, key=lambda t: len(t["notes"]))

    tempos_global: list[tuple[int, int]] = []
    time_sig = (4, 4)
    key_name = ""
    for t in tracks:
        tempos_global.extend(t["tempos"])
        if t["time_sig"] and time_sig == (4, 4):
            time_sig = t["time_sig"]
        if t["key_name"] and not key_name:
            key_name = t["key_name"]
    if not tempos_global:
        tempos_global = [(0, 500000)]
    tempos_global.sort()
    tick_to_sec = _tick_to_sec_map(tempos_global, ppq)
    bpm = 60e6 / tempos_global[0][1]

    raw = sorted(chosen["notes"], key=lambda n: (n[0], n[2]))
    # keep a monophonic line: if notes overlap, cut the previous note at the new onset
    fixed: list[list[int]] = []
    for start, end, pitch, vel, ch in raw:
        if fixed and start < fixed[-1][1]:
            fixed[-1][1] = start
        fixed.append([start, end, pitch, vel, ch])
    fixed = [n for n in fixed if n[1] > n[0]]

    notes: list[ScoreNote] = []
    for i, (start, end, pitch, vel, ch) in enumerate(fixed):
        notes.append(ScoreNote(
            index=i, pitch=pitch, velocity=vel,
            start_tick=start, end_tick=end,
            start_beat=start / ppq, end_beat=end / ppq,
            start_sec=tick_to_sec(start), end_sec=tick_to_sec(end),
            program=chosen["program"] if chosen["program"] is not None else 71,
        ))

    key_sig_sf = _key_name_to_sf(key_name)
    sf, tonic, mode = _infer_key(notes, key_sig_sf, notes[-1].pitch % 12)

    score = Score(
        path=str(path), track_name=chosen["name"], program=notes[0].program,
        bpm=bpm, ppq=ppq, time_sig=time_sig, key_sig_sf=sf,
        key_sig_minor=(mode == "minor"), tonic=tonic, mode=mode,
        notes=notes, tempo_changes=tempos_global,
    )
    _segment_phrases(score)
    return score


def _segment_phrases(score: Score) -> None:
    """Split notes into phrases at rests. Gaps >= 0.45 beats (and >= 0.2 s) start a new phrase."""
    notes = score.notes
    bar_beats = score.bar_beats
    groups: list[list[int]] = []
    cur: list[int] = [0]
    for i in range(1, len(notes)):
        prev = notes[i - 1]
        n = notes[i]
        gap_beat = n.start_beat - prev.end_beat
        gap_sec = n.start_sec - prev.end_sec
        if gap_beat >= 0.45 or gap_sec >= 0.28:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)

    phrases: list[Phrase] = []
    for pi, idxs in enumerate(groups):
        pnotes = [notes[i] for i in idxs]
        max_pitch = max(n.pitch for n in pnotes)
        # peak note: highest pitch; tie-break by longer written duration then earlier
        peak = max(idxs, key=lambda i: (notes[i].pitch, notes[i].dur_beats, -notes[i].start_beat))
        final_pc = (pnotes[-1].pitch - score.tonic) % 12
        cadence = "tonic" if final_pc == 0 else ("dominant" if final_pc == 7 else "other")
        phrases.append(Phrase(
            index=pi, note_indices=idxs,
            start_beat=pnotes[0].start_beat,
            end_beat=pnotes[-1].end_beat,
            peak_note=peak, cadence=cadence,
            max_pitch=max_pitch, min_pitch=min(n.pitch for n in pnotes),
            mean_pitch=float(np.mean([n.pitch for n in pnotes])),
        ))
    global_max = max(n.pitch for n in notes)
    climax_candidates = [p for p in phrases if p.max_pitch == global_max]
    if climax_candidates:
        # last phrase containing the top pitch (the arrival/peak of the melody)
        climax_candidates[-1].is_climax = True
    score.phrases = phrases
    for pi, p in enumerate(phrases):
        for k, i in enumerate(p.note_indices):
            n = notes[i]
            n.phrase = pi
            n.idx_in_phrase = k
            n.beat_in_bar = (n.start_beat % bar_beats)
            n.bar_index = int(n.start_beat // bar_beats)
