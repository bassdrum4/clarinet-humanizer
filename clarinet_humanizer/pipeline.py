"""End-to-end pipeline: MIDI score -> expressive performance -> audio + MIDI outputs."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .audio import TARGET_LUFS, encode_mp3, measure_loudness, normalize_to_wav, probe
from .midi_writer import write_performance_midi
from .performance import Performance, StyleParams, plan_performance, plan_plain
from .sampler import SR, load_samples, render_performance
from .score import load_score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS = ROOT / "assets" / "vsco_clarinet"


def _note_table(perf: Performance) -> list[dict]:
    rows = []
    for pn in perf.notes:
        rows.append({
            "index": pn.score_index, "pitch": pn.pitch, "mode": pn.mode,
            "onset": round(pn.onset, 4), "end": round(pn.end, 4),
            "dur": round(pn.end - pn.onset, 4),
            "dyn_db": round(pn.dyn_db, 2),
            "intonation_cents": round(pn.intonation_cents, 1),
            "vibrato_depth": round(pn.vibrato_depth, 2),
            "written_onset": round(pn.written_onset, 4),
            "written_end": round(pn.written_end, 4),
            "is_peak": pn.is_peak, "is_phrase_final": pn.is_phrase_final,
            "is_final": pn.is_final, "phrase": pn.phrase_index,
        })
    return rows


def _report_tempo_points(points) -> list[tuple[float, float]]:
    """Sorted (beat, multiplier) pairs; same rule as the planner: on equal beat the later point wins."""
    by_x: dict[float, float] = {}
    for b, m in points:
        by_x[float(b)] = float(m)
    return [(round(b, 3), round(m, 4)) for b, m in sorted(by_x.items())]


def humanize_midi(midi_path: str | Path, out_dir: str | Path, assets_dir: str | Path | None = None,
                  params: StyleParams | None = None, target_lufs: float = TARGET_LUFS,
                  make_plain: bool = True, make_mp3: bool = True, stem: str | None = None,
                  verbose: bool = True) -> dict:
    t_start = time.time()
    midi_path = Path(midi_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or midi_path.stem
    params = params or StyleParams()
    assets = Path(assets_dir) if assets_dir else DEFAULT_ASSETS
    if not assets.is_dir():
        raise FileNotFoundError(f"sample folder not found: {assets}. Run scripts/fetch_vsco_clarinet.py first.")

    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        if verbose:
            print(msg, flush=True)

    log(f"score: {midi_path}")
    score = load_score(midi_path)
    log(f"  {len(score.notes)} notes, {len(score.phrases)} phrases, {score.bpm:.1f} BPM, "
        f"{score.mode} tonic {score.tonic}, program {score.program}")

    log("loading VSCO 2 CE clarinet samples ...")
    samples = load_samples(assets)
    log(f"  samples: {len(samples.sus)} sustain layers, {len(samples.stac)} staccato layers, roots {samples.roots}")

    if make_plain:
        log("planning + rendering the plain reference ...")
        plain_perf = plan_plain(score, params)
        plain_audio = render_performance(plain_perf, samples, reverb_wet=0.24, seed=params.seed + 17)
        plain_wav = out_dir / f"{stem}_plain.wav"
        plain_stats = normalize_to_wav(plain_audio, SR, plain_wav, target_lufs=target_lufs)
        plain_out = {"wav": str(plain_wav), "lufs": round(float(plain_stats.get("input_i", 0.0)), 2),
                     "true_peak": round(float(plain_stats.get("input_tp", 0.0)), 2),
                     "duration_planned": round(plain_perf.duration, 3)}
        if make_mp3:
            mp3 = encode_mp3(plain_wav, out_dir / f"{stem}_plain.mp3")
            plain_out["mp3"] = str(mp3)
            plain_out["mp3_info"] = probe(mp3)
        log(f"  plain: {plain_out['lufs']} LUFS, planned {plain_perf.duration:.2f}s")
    else:
        plain_perf = None
        plain_out = None

    log("planning the expressive performance ...")
    perf = plan_performance(score, params)
    for ph in score.phrases:
        pns = [perf.notes[i] for i in ph.note_indices]
        modes = " ".join(pn.mode[0].upper() for pn in pns)
        log(f"  phrase {ph.index}: {modes} dyn {min(p.dyn_db for p in pns):.1f}..{max(p.dyn_db for p in pns):.1f} dB, "
            f"t {pns[0].onset:.2f}..{pns[-1].end:.2f}s, breaths {sum(1 for b in perf.breaths if pns[0].onset - 0.6 < b.start <= pns[0].onset)}")

    log("rendering the expressive performance ...")
    exp_audio = render_performance(perf, samples, reverb_wet=0.24, seed=params.seed + 991)
    exp_wav = out_dir / f"{stem}_expressive.wav"
    exp_stats = normalize_to_wav(exp_audio, SR, exp_wav, target_lufs=target_lufs)
    exp_out: dict = {
        "wav": str(exp_wav),
        "lufs": round(float(exp_stats.get("input_i", 0.0)), 2),
        "true_peak": round(float(exp_stats.get("input_tp", 0.0)), 2),
        "lra": round(float(exp_stats.get("input_lra", 0.0)), 2),
        "duration_planned": round(perf.duration, 3),
    }
    if make_mp3:
        mp3 = encode_mp3(exp_wav, out_dir / f"{stem}_expressive.mp3")
        exp_out["mp3"] = str(mp3)
        exp_out["mp3_info"] = probe(mp3)

    exp_mid = out_dir / f"{stem}_expressive.mid"
    write_performance_midi(perf, exp_mid, program=score.program if score.program else 71,
                           name=f"{stem} (humanized)")
    exp_out["mid"] = str(exp_mid)

    report = {
        "input": str(midi_path), "stem": stem,
        "style_params": asdict(params),
        "score": {
            "notes": len(score.notes), "phrases": len(score.phrases), "bpm": score.bpm,
            "time_sig": list(score.time_sig), "tonic": score.tonic, "mode": score.mode,
        },
        "plain": plain_out,
        "expressive": exp_out,
        "expressive_notes": _note_table(perf),
        "plain_notes": _note_table(plain_perf) if plain_perf else [],
        "breaths": [{"start": round(b.start, 3), "duration": round(b.duration, 3), "level": b.level} for b in perf.breaths],
        "tempo_points": _report_tempo_points(perf.tempo_points),
        "phrase_levels": [tuple(round(float(x), 2) for x in lv) for lv in perf.phrase_levels],
        "elapsed_s": round(time.time() - t_start, 1),
        "log": logs,
    }
    report_path = out_dir / f"{stem}_report.json"
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"expressive: {exp_out['lufs']} LUFS, planned {perf.duration:.2f}s -> {exp_wav}")
    log(f"report: {report_path}  (done in {report['elapsed_s']}s)")
    return report
