"""Write an expressive performance MIDI (timing, velocities, CC11 expression, pitch bend).

Timing is carried by event positions on a fixed 120 BPM tick grid, so any
sequencer plays the humanized timing.  Pitch bend uses an RPN pitch-bend
sensitivity of +-12 semitones, so slur glides never clip.
"""
from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from .performance import Performance

PPQ = 480
TEMPO_US = 500_000          # 120 BPM -> 960 ticks per second
TICKS_PER_SEC = PPQ * 1_000_000 / TEMPO_US
BEND_RANGE_SEMITONES = 12   # pitch-bend sensitivity RPN value
BEND_FULL_SCALE = 100.0 * BEND_RANGE_SEMITONES   # cents at pitch wheel +-8191


def _s(v: float) -> int:
    return int(round(float(v)))


def write_performance_midi(perf: Performance, path: str | Path, program: int = 71,
                           channel: int = 0, name: str = "Clarinet") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    events: list[tuple[int, int, object]] = []   # (tick, order, message)

    events.append((0, 0, mido.MetaMessage("track_name", name=name, time=0)))
    events.append((0, 1, mido.MetaMessage("set_tempo", tempo=TEMPO_US, time=0)))
    events.append((0, 2, mido.Message("program_change", channel=channel, program=program, time=0)))
    # initial neutral controllers
    events.append((0, 3, mido.Message("control_change", channel=channel, control=11, value=100, time=0)))
    events.append((0, 3, mido.Message("control_change", channel=channel, control=7, value=110, time=0)))
    events.append((0, 4, mido.Message("pitchwheel", channel=channel, pitch=0, time=0)))
    # RPN 0: pitch-bend sensitivity = +-12 semitones (Data Entry MSB = 12), then deselect RPN
    for cc, val in ((101, 0), (100, 0), (6, BEND_RANGE_SEMITONES), (38, 0), (101, 127), (100, 127)):
        events.append((0, 3, mido.Message("control_change", channel=channel, control=cc, value=val, time=0)))

    for i, pn in enumerate(perf.notes):
        t_on = pn.render_start
        t_off = pn.render_end
        vel = int(np.clip(round(64 + 3.4 * pn.dyn_db), 18, 118))
        events.append((_s(t_on * TICKS_PER_SEC), 10, mido.Message("note_on", channel=channel, note=pn.pitch, velocity=vel, time=0)))
        events.append((_s(max(t_off, t_on + 0.03) * TICKS_PER_SEC), 5, mido.Message("note_off", channel=channel, note=pn.pitch, velocity=0, time=0)))

    # controller curves: expression (CC11) and pitch bend every 16 ms
    total = perf.duration + 0.25
    grid = np.arange(0.0, total, 0.016)
    prev_val = None
    for t in grid:
        d = float(np.interp(t, perf.dyn_grid_t, perf.dyn_grid_db))
        val = int(np.clip(round(100 + 4.2 * d), 1, 127))
        if val != prev_val:
            events.append((_s(t * TICKS_PER_SEC), 3, mido.Message("control_change", channel=channel, control=11, value=val, time=0)))
            prev_val = val
    # pitch bend: per-note curve sampled in 16 ms steps
    for pn in perf.notes:
        from .sampler import pitch_cents  # local import to avoid cycles at module import
        t0 = pn.render_start
        n = max(2, int(round((pn.render_end - t0) / 0.016)) + 1)
        ts = t0 + np.arange(n) * 0.016
        cents = pitch_cents(pn, ts)
        # skip release-only tails
        pb_vals = np.clip(np.round(cents / BEND_FULL_SCALE * 8191), -8191, 8191).astype(int)
        last = None
        for t, pb in zip(ts, pb_vals):
            if last is None or abs(int(pb) - int(last)) >= 6:
                events.append((max(0, _s(t * TICKS_PER_SEC)), 6, mido.Message("pitchwheel", channel=channel, pitch=int(pb), time=0)))
                last = pb
    events.append((_s(total * TICKS_PER_SEC), 0, mido.Message("pitchwheel", channel=channel, pitch=0, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    track = mido.MidiTrack()
    last_tick = 0
    for tick, _, msg in events:
        tick = max(tick, last_tick)
        msg.time = tick - last_tick
        last_tick = tick
        track.append(msg)
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    mid.tracks.append(track)
    mid.save(str(path))
    return path
