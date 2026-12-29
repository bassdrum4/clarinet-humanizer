# clarinet-humanizer

Turn a plain solo-clarinet MIDI into an expressive, human-sounding performance.

Input: one monophonic clarinet line (written tempo, flat velocities, no expression).
Output: two renderings with the same free clarinet sound — a mechanical reference
(`*_plain`) and the humanized take (`*_expressive`) — plus an expressive MIDI.

Built and tuned on `blue_skip.mid` (39 notes, 4 phrases, Bb major, 100 BPM), but works
on any solo clarinet MIDI in a similar form (General MIDI program 71, or any single
melodic track). `blue_skip.mid` is the local test case and is not committed: copy any
solo clarinet MIDI to `work/piece.mid`.

## Quick start

```bash
cd clarinet-humanizer
python -m venv .venv                 # or: python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/fetch_vsco_clarinet.py      # ~66 MB, one time
# copy any solo clarinet MIDI to work/piece.mid, then:
.venv/Scripts/python scripts/humanize.py work/piece.mid --out outputs/piece
```

On Linux/macOS use `.venv/bin/python`. `ffmpeg` and `ffprobe` must be on `PATH`
(loudness normalization and MP3 encoding). On Windows the `clarinet-humanizer` venv
can borrow the system packages with `python -m venv --system-site-packages .venv`.

### Outputs (in `--out`, default `outputs/<stem>/`)

| File | What it is |
|---|---|
| `<stem>_plain.wav` / `.mp3` | Mechanical reference: written tempo, uniform velocity, same sound and reverb |
| `<stem>_expressive.wav` / `.mp3` | Humanized performance |
| `<stem>_expressive.mid` | Performance MIDI: humanized note timing, velocities, CC11 expression, pitch bend (±12 semitone bend range) |
| `<stem>_report.json` | Timing, dynamics, articulation, intonation, breaths, tempo map |

Both WAVs are normalized to −16 LUFS (static gain, peak ≤ −1 dBFS); MP3 is 192 kbps.

### Options

```
--out DIR            output folder (default outputs/<stem>)
--assets DIR         sample folder (default assets/vsco_clarinet)
--stem NAME          output file stem
--lufs N             target loudness (default -16 LUFS)
--seed N             random seed for performance variation
--tempo-rubato X     rubato amount, 0..1.5 (default 1.15)
--vibrato X          vibrato amount, 0..2 (default 1.1)
--micro-timing MS    random onset jitter std-dev in ms (default 8.5)
--phrase-gap BEATS   extra gap inserted between phrases (default 0.45)
--breaths            add synthesized breath noise in phrase gaps (default: off)
--no-plain           skip the plain reference
--no-mp3             skip MP3 encoding
```

## How it works

1. **Score analysis** (`clarinet_humanizer/score.py`) — parses the MIDI into notes, key
   (key signature or Krumhansl profile), meter, bars and phrases (split at rests and
   cadences), and marks each phrase's peak note and the climax phrase.
2. **Performance planning** (`performance.py`) — `plan_performance(score, StyleParams)`:
   - *Articulation*: legato slur inside motifs, soft tonguing at phrase attacks and
     after leaps, short staccato for the piece's very short staccato notes (about a
     third of the slot to the next note, leaving a clear gap before it). Slurred
     notes are joined with an equal-power crossfade centred on the next onset, so the
     line stays smooth through every finger change.
   - *Dynamics*: per-phrase arcs that rise to the melodic peak and relax at the
     cadence; phrases build to the climax, and a closing phrase that is not the
     climax relaxes into a softer echo (a climax in the last phrase stays loudest).
     The dynamic curve is blended smoothly across notes: note accents and long-note
     swells are gentle, and a Gaussian smoothing pass removes abrupt per-note steps.
     The final note is a plain morendo (no opening swell), held through a longer
     soft release (a final staccato note keeps its short release). Dynamics also
     shape tone continuously: louder is brighter, softer is only a little darker
     (a gentle high-shelf tilt that follows the loudness curve in time; the plain
     reference gets no tilt); the final note lifts slightly as it fades so the
     ending stays light.
   - *Timing*: expressive tempo map with phrase broadening, cadence ritardando,
     agogic accents, small random micro-timing; each phrase keeps its rubato shape
     (`rubato_keep`, default 1.0 keeps all of it) while its end stays anchored to the
     nominal grid, so the whole piece does not drift. Breath noise is off by
     default: a listener picked out the synthesized breaths in the phrase gaps, so
     the default performance has none (`--breaths` turns on varied breath noise in
     rests between phrases). The final note is held and released freely.
   - *Pitch*: gentle intonation drift, short attack scoops on tongued notes, vibrato
     on longer notes with a slow rate wobble, legato glides between slurred notes,
     and intonation that follows the dynamic level (louder notes sit a little sharper).
   - `plan_plain()` builds the mechanical reference at the written tempo with a
     constant dynamic and every note tongued, using the same sound and reverb, so
     the comparison isolates humanization.
   - Tempo changes in the input are honored: a written-time map follows the MIDI
     tempo events for both the plain reference and the expressive timing.
3. **Rendering** (`sampler.py`) — a small NumPy/SciPy clarinet sampler for the VSCO 2
   CE samples. Per note it plays the **single** sustain layer closest to that note's
   mean dynamic (the three layers are separate recordings of the same notes and
   cancel if summed), with continuous loudness gain, vibrato, pitch curves and
   envelopes in software. Tongued notes get a short staccato attack transient;
   staccato notes use a single staccato layer; phrases are joined legato with short
   equal-power crossfades; each note's gain is calibrated to its planned dynamic
   using its actual playback RMS (so sample level drift does not blur the phrase
   shapes); optional breath noise (`--breaths`) varies in length, level and colour;
   a synthetic stereo room impulse response adds a light space. Samples are tuning-corrected at load
   (harmonic-FFT pitch detection + polyphase resampling).
4. **Finishing** (`audio.py`) — decode, measure integrated loudness with ffmpeg
   `loudnorm`, normalize with static gain, encode MP3 with `libmp3lame`.
5. **Expressive MIDI** (`midi_writer.py`) — writes a standard MIDI file with the
   humanized note timing (carried by event positions on a fixed 120 BPM tick grid),
   velocities, CC11 expression and pitch bend, plus an RPN pitch-bend-sensitivity
   message (±12 semitones).

## Sound library

[VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE) solo clarinet
(`Woodwinds/Clarinet/`), Versilian Studios, **CC0 1.0**. The repo does not commit the
audio; `scripts/fetch_vsco_clarinet.py` downloads the 97 WAVs (33 long sustains; 64
staccato files that map to 66 velocity/round-robin layers; 44.1 kHz stereo) into
`assets/vsco_clarinet/`.

## Diagnostics

| Script | Use |
|---|---|
| `scripts/dump_score.py PIECE.mid` | Print notes, bars, phrases, peaks and cadences |
| `scripts/evaluate.py OUTPUT_DIR` | Plain vs expressive audio metrics (loudness, brightness, pitch stability) |
| `scripts/check_pitch.py OUTPUT_DIR` | Tuning of every note against its intended pitch |
| `scripts/inspect_audio.py OUTPUT_DIR` | Per-note levels/brightness, breaths, level tracking and `analysis.png` |

## Layout

```
clarinet_humanizer/
  score.py        MIDI -> notes, key, bars, phrases
  performance.py  Score -> Performance (timing, dynamics, articulation, pitch)
  sampler.py      Performance -> stereo float audio (VSCO samples, reverb, optional breaths)
  audio.py        loudness normalization, MP3, ffprobe helpers
  midi_writer.py  Performance -> expressive .mid
  pipeline.py     end-to-end orchestration + report
scripts/
  humanize.py             CLI
  fetch_vsco_clarinet.py  sample downloader
  dump_score.py, evaluate.py, check_pitch.py, inspect_audio.py
assets/vsco_clarinet/     downloaded samples (gitignored)
work/                     local inputs and caches (gitignored)
outputs/                  rendered results (gitignored)
```

## Notes and limits

- Built for a single monophonic solo clarinet line; chords or multiple instruments are
  not handled. Input tempo changes are followed; rubato is shaped on top of them.
- Sample roots cover 11 pitches; other notes are resampled from the nearest root
  (up to a few semitones), which is fine for a clarinet's even timbre.
- `blue_skip.mid` is the development test case; its rendered outputs are not committed.
