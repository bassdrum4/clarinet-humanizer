"""Print a quick score analysis (notes, bars, phrases)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clarinet_humanizer.score import load_score, pitch_name  # noqa: E402

if __name__ == "__main__":
    sc = load_score(sys.argv[1] if len(sys.argv) > 1 else "work/blue_skip.mid")
    print(f"track={sc.track_name!r} program={sc.program} bpm={sc.bpm:.2f} ts={sc.time_sig} "
          f"key_sig_sf={sc.key_sig_sf} -> {pitch_name(60 + sc.tonic)[:-1]} {sc.mode}")
    print(f"notes={len(sc.notes)} phrases={len(sc.phrases)} total_beats={sc.total_beats:.3f}")
    for p in sc.phrases:
        print(f"\nPhrase {p.index}: beats {p.start_beat:.3f}-{p.end_beat:.3f} "
              f"range {pitch_name(p.min_pitch)}-{pitch_name(p.max_pitch)} "
              f"peak={pitch_name(sc.notes[p.peak_note].pitch)}@{sc.notes[p.peak_note].start_beat:.2f} "
              f"cadence={p.cadence} climax={p.is_climax}")
        for i in p.note_indices:
            n = sc.notes[i]
            mark = []
            if i == p.peak_note:
                mark.append("PEAK")
            if i == p.note_indices[-1]:
                mark.append("END")
            print(f"  {i:2d} {pitch_name(n.pitch):4s} beat={n.start_beat:6.3f} dur={n.dur_beats:5.3f} "
                  f"bar={n.bar_index + 1} bib={n.beat_in_bar:5.3f} vel={n.velocity:3d} {' '.join(mark)}")
