# clarinet-humanizer

Turn a plain solo-clarinet MIDI into an expressive, human-sounding performance.

Input: one monophonic clarinet line (written tempo, flat velocities, no expression).
Output: two renderings with the same free clarinet sound — a mechanical reference
(`*_plain`) and the humanized take (`*_expressive`) — plus an expressive MIDI.

First built on `blue_skip.mid` (39 notes, 4 phrases, Bb major, 100 BPM); the v5
sound and phrasing were tuned against a real solo clarinet recording of the 8-bar
Vulpius melody and checked on two Bach10 chorale clarinet parts. Works on any solo
clarinet MIDI in a similar form (General MIDI program 71, or any single melodic
track). `blue_skip.mid` is the local test case and is not committed: copy any solo
clarinet MIDI to `work/piece.mid`.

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
--vibrato X          vibrato amount, 0..2 (default 0.5)
--micro-timing MS    random onset jitter std-dev in ms (default 8.5)
--phrase-gap BEATS   extra gap inserted between phrases (default 0.30)
--breaths            add synthesized breath noise in phrase gaps (default: off)
--no-plain           skip the plain reference
--no-mp3             skip MP3 encoding
```

## How it works

1. **Score analysis** (`clarinet_humanizer/score.py`) — parses the MIDI into notes, key
   (key signature or Krumhansl profile), meter, bars and phrases (split at rests and
   cadences), and marks each phrase's peak note and the climax phrase.
2. **Performance planning** (`performance.py`) — `plan_performance(score, StyleParams)`:
   - *Articulation*: a MIDI score has no slurs, so most notes are lightly tongued.
     Only short notes (eighth-note or shorter) moving by step and starting off the
     beat are slurred into small pairs or groups; repeated notes, leaps of a fourth
     or more, downbeats and long notes are always tongued. Slurred notes are joined
     with an equal-power crossfade centred on the next onset, so the line stays
     smooth through every finger change. A tongued note ends ~30 ms before the next
     onset (a small air gap) and starts with a soft reed attack: the sustain fades in
     over about 45 ms with a quiet attack transient layered at low gain. The piece's
     very short notes become staccato: a short staccato sample cut to about a third
     of the slot, leaving a clear gap before the next note.
   - *Dynamics*: per-phrase arcs that rise to the melodic peak and relax at the
     cadence; phrases build to the climax, and a closing phrase that is not the
     climax relaxes into a softer echo (a climax in the last phrase stays loudest).
     Higher notes carry a small register lift (0.45 dB per semitone above the
     piece's median pitch, clipped to ±3.5 dB), so the high register speaks
     without pushing the whole phrase. The dynamic curve is blended smoothly across notes:
     note accents and long-note swells are gentle, and a Gaussian smoothing pass
     removes abrupt per-note steps.
     The final note is a plain morendo (no opening swell), held through a longer
     soft release (a final staccato note keeps its short release). Dynamics also
     shape tone continuously: louder is brighter, softer is only a little darker
     (a gentle high-shelf tilt that follows the loudness curve in time; the plain
     reference gets no tilt); the final note lifts slightly as it fades so the
     ending stays light.
   - *Timing*: expressive tempo map with light phrase broadening (0.2–0.6%), cadence
     ritardando, agogic accents, small random micro-timing; each phrase keeps its
     rubato shape (`rubato_keep`, default 1.0 keeps all of it) while its end stays
     anchored to the nominal grid, so the whole piece does not drift. Breaths are
     off by default: a listener picked out the synthesized breaths in the phrase
     gaps, so the default performance has none (`--breaths` turns on varied breath
     noise in rests between phrases), and a phrase gap adds only 0.30 beat of rest.
     The final note is held at written length and released with a soft morendo.
   - *Pitch*: gentle intonation drift (σ 2.4 cents), short attack scoops on tongued
     notes, subtle vibrato on longer notes with a slow rate wobble, legato glides
     between slurred notes, and intonation that follows the dynamic level (louder
     notes sit a little sharper).
   - `plan_plain()` builds the mechanical reference at the written tempo with a
     constant dynamic and every note tongued, using the same sound and reverb, so
     the comparison isolates humanization.
   - Tempo changes in the input are honored: a written-time map follows the MIDI
     tempo events for both the plain reference and the expressive timing.
3. **Rendering** (`sampler.py`) — a small NumPy/SciPy clarinet sampler for the VSCO 2
   CE samples. Samples are tuning-corrected at load (harmonic-FFT pitch detection +
   polyphase resampling). Per note the sampler plays one sustain sample:
   - *Sustain layer 3 always.* The three VSCO layers are separate recordings; on
     several roots layers 1 and 2 are nearly a pure fundamental (3rd harmonic about
     40 dB down) and sound like a sine whistle. Layer 3 carries the full clarinet
     harmonics on every root, so all dynamics use it and reach soft levels with
     calibrated gain (plus the small dynamic brightness tilt) instead of switching
     to a thin recording.
   - *Root chosen by harmonic richness.* Every note picks the richest clean root
     within ±4 semitones (harmonic-profile score: upper-harmonic energy vs the
     fundamental, with penalties for very dull, sparse or octave-heavy samples and
     for large shifts), then resamples it to the exact pitch. This avoids the few
     dull roots in the library wherever a richer neighbour exists.
   - *Fixed instrument tone.* A pitch-independent EQ shapes the whole instrument:
     low shelf 320 Hz −2 dB, peaking 900 Hz +3 dB (Q 0.65) and high shelf 3 kHz
     +1 dB. It applies to both the plain and the expressive render.
   - *Space and room tone.* Dry signal → high-pass 45 Hz → synthetic stereo room
     impulse response (RT60 0.90 s, 12 ms pre-delay, 13% wet, tail low-pass 4.2 kHz)
     → low-level band-limited room tone (70–5000 Hz, −66 dBFS RMS) so rests and gaps
     are not digital silence → fade-in/out. The tail is capped at 1 s past the last
     note.

   Vibrato, dynamics, pitch curves and envelopes are written in software; each
   note's gain is calibrated to its planned dynamic using its actual playback RMS
   (so sample level drift does not blur the phrase shapes); tongued notes get a
   quiet staccato attack transient; slurred notes use a short equal-power crossfade;
   staccato notes use a single staccato layer; optional breath noise (`--breaths`)
   varies in length, level and colour.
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
- Sample roots cover 11 pitches; other notes are resampled from a root within 4
  semitones, which is fine for a clarinet's even timbre.
- The v5 sound settings (sustain layer choice, rich-root choice, tone EQ, soft
  attacks, mostly tongued articulation, subtle vibrato, short room) were set
  against a real solo clarinet recording (the 8-bar Vulpius melody, human timing
  and spectrum measured with DTW alignment).
- `blue_skip.mid` is the development test case; its rendered outputs are not committed.
