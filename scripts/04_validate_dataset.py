"""
04_validate_dataset.py  (v2 - auto-fixes overlaps instead of failing)
----------------------------------------------------------------------
Overlapping segments in RTTM files are normal output from Pyannote when
speakers talk over each other. Rather than excluding these files, this
script auto-fixes them by trimming the earlier segment's end to where
the next segment begins.

Fixes applied:
  1. Overlapping segments  → trim earlier segment end
  2. Very short segments   → remove if < MIN_SEGMENT_DURATION
  3. Segments past audio   → trim to audio duration

Then writes train/val splits from all fixed files.

Usage:
    python scripts/04_validate_dataset.py \
        --wav_dir   data/audio_wav \
        --rttm_dir  data/rttm \
        --split_dir data/splits
"""

import argparse
import random
import subprocess
import sys
from pathlib import Path


MIN_SEGMENT_DURATION = 0.3   # seconds — remove segments shorter than this after fixing


def get_audio_duration(wav_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def read_rttm(rttm_path: Path) -> list:
    segments = []
    with open(rttm_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9 or parts[0] != "SPEAKER":
                continue
            try:
                start    = float(parts[3])
                duration = float(parts[4])
                speaker  = parts[7]
                segments.append({
                    "start":   round(start, 4),
                    "end":     round(start + duration, 4),
                    "speaker": speaker,
                })
            except ValueError:
                continue
    return sorted(segments, key=lambda x: x["start"])


def write_rttm(segments: list, file_id: str, rttm_path: Path):
    with open(rttm_path, "w") as f:
        for seg in segments:
            duration = seg["end"] - seg["start"]
            if duration <= 0:
                continue
            f.write(
                f"SPEAKER {file_id} 1 "
                f"{seg['start']:.3f} {duration:.3f} "
                f"<NA> <NA> {seg['speaker']} <NA> <NA>\n"
            )


def fix_segments(segments: list, audio_dur: float) -> tuple:
    """
    Apply three fixes in order:
      1. Trim segments that extend past audio end
      2. Trim earlier segment when it overlaps with the next one
      3. Remove segments shorter than MIN_SEGMENT_DURATION

    Returns (fixed_segments, fix_report_dict)
    """
    fixes = {"trimmed_end": 0, "overlap_fixed": 0, "short_removed": 0}

    # ── Fix 1: trim past audio end ────────────────────────────────────────────
    result = []
    for seg in segments:
        if audio_dur > 0 and seg["start"] >= audio_dur:
            fixes["trimmed_end"] += 1
            continue
        if audio_dur > 0 and seg["end"] > audio_dur:
            seg = {**seg, "end": round(audio_dur, 4)}
            fixes["trimmed_end"] += 1
        result.append(seg)
    segments = result

    # ── Fix 2: resolve overlaps by trimming earlier segment ───────────────────
    result = []
    for i, seg in enumerate(segments):
        if result and result[-1]["end"] > seg["start"]:
            # Trim previous segment's end to this segment's start
            prev = result[-1]
            result[-1] = {**prev, "end": seg["start"]}
            fixes["overlap_fixed"] += 1
        result.append(dict(seg))
    segments = result

    # ── Fix 3: remove very short segments ────────────────────────────────────
    result = []
    for seg in segments:
        if (seg["end"] - seg["start"]) >= MIN_SEGMENT_DURATION:
            result.append(seg)
        else:
            fixes["short_removed"] += 1
    segments = result

    return segments, fixes


def check_and_fix(wav_path: Path, rttm_path: Path) -> dict:
    issues  = []
    reports = []

    if not wav_path.exists():
        return {"ok": False, "issues": [f"WAV missing: {wav_path}"], "fixes": {}}
    if not rttm_path.exists():
        return {"ok": False, "issues": [f"RTTM missing: {rttm_path}"], "fixes": {}}

    audio_dur = get_audio_duration(wav_path)
    if audio_dur < 10:
        issues.append(f"Audio too short: {audio_dur:.1f}s")

    segments = read_rttm(rttm_path)
    if not segments:
        return {"ok": False, "issues": ["RTTM is empty"], "fixes": {},
                "audio_dur": audio_dur, "n_segments": 0, "speakers": []}

    speakers = sorted(set(s["speaker"] for s in segments))
    if len(speakers) < 2:
        issues.append(f"Only 1 speaker: {speakers}")

    # Count issues before fixing
    n_overlaps = sum(
        1 for i in range(len(segments) - 1)
        if segments[i]["end"] > segments[i + 1]["start"] + 0.05
    )
    n_short = sum(1 for s in segments if (s["end"] - s["start"]) < MIN_SEGMENT_DURATION)

    # Apply fixes
    fixed_segments, fixes = fix_segments(segments, audio_dur)

    # Overwrite RTTM with fixed version
    if fixes["overlap_fixed"] > 0 or fixes["short_removed"] > 0 or fixes["trimmed_end"] > 0:
        write_rttm(fixed_segments, wav_path.stem, rttm_path)

    if fixes["overlap_fixed"] > 0:
        reports.append(f"Fixed {fixes['overlap_fixed']} overlap(s)")
    if fixes["short_removed"] > 0:
        reports.append(f"Removed {fixes['short_removed']} short segment(s)")
    if fixes["trimmed_end"] > 0:
        reports.append(f"Trimmed {fixes['trimmed_end']} segment(s) past audio end")

    # Final speaker check after fixing
    final_speakers = sorted(set(s["speaker"] for s in fixed_segments))
    if len(final_speakers) < 2:
        issues.append(f"Only 1 speaker after fixes: {final_speakers}")

    covered   = sum(s["end"] - s["start"] for s in fixed_segments)
    coverage  = covered / audio_dur if audio_dur > 0 else 0

    return {
        "ok":          len(issues) == 0,
        "issues":      issues,
        "fixes":       fixes,
        "fix_summary": ", ".join(reports) if reports else "none",
        "audio_dur":   round(audio_dur, 1),
        "n_segments":  len(fixed_segments),
        "speakers":    final_speakers,
        "coverage":    round(coverage, 2),
        "before": {
            "n_segments": len(segments),
            "n_overlaps": n_overlaps,
            "n_short":    n_short,
        }
    }


def write_splits(good_ids: list, split_dir: Path, val_ratio: float = 0.2, seed: int = 42):
    split_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    ids = good_ids.copy()
    random.shuffle(ids)
    n_val     = max(1, round(len(ids) * val_ratio))
    val_ids   = ids[:n_val]
    train_ids = ids[n_val:]
    (split_dir / "train.txt").write_text("\n".join(sorted(train_ids)) + "\n")
    (split_dir / "val.txt").write_text(  "\n".join(sorted(val_ids))   + "\n")
    return train_ids, val_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir",   default="data/audio_wav")
    parser.add_argument("--rttm_dir",  default="data/rttm")
    parser.add_argument("--split_dir", default="data/splits")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--report",    default="validation_report.txt")
    args = parser.parse_args()

    wav_dir   = Path(args.wav_dir)
    rttm_dir  = Path(args.rttm_dir)
    split_dir = Path(args.split_dir)

    wav_files = sorted(wav_dir.glob("*.wav"))
    if not wav_files:
        print(f"[ERROR] No .wav files in {wav_dir}")
        sys.exit(1)

    print(f"Validating and fixing {len(wav_files)} file pair(s)...\n")

    all_reports = []
    good_ids    = []
    bad_ids     = []

    for i, wav_path in enumerate(wav_files, 1):
        rttm_path = rttm_dir / f"{wav_path.stem}.rttm"
        report    = check_and_fix(wav_path, rttm_path)
        report["file_id"] = wav_path.stem

        status = "OK " if report["ok"] else "FAIL"
        print(
            f"[{i:02d}/{len(wav_files)}] {status}  {wav_path.name:<30}  "
            f"dur={report.get('audio_dur','?')}s  "
            f"segs={report.get('n_segments','?')}  "
            f"spk={report.get('speakers',[])}  "
            f"cov={report.get('coverage','?')}"
        )

        fix_summary = report.get("fix_summary", "")
        if fix_summary and fix_summary != "none":
            print(f"          FIXED: {fix_summary}")
        for iss in report.get("issues", []):
            print(f"          ERROR: {iss}")

        all_reports.append(report)
        if report["ok"]:
            good_ids.append(wav_path.stem)
        else:
            bad_ids.append(wav_path.stem)

    train_ids, val_ids = write_splits(good_ids, split_dir, args.val_ratio, args.seed)

    # Write report
    with open(args.report, "w") as f:
        f.write(f"Validation report\n")
        f.write(f"Total: {len(wav_files)}  Good: {len(good_ids)}  Bad: {len(bad_ids)}\n")
        f.write(f"Train: {len(train_ids)}  Val: {len(val_ids)}\n\n")
        f.write(f"{'File':<30} {'Status':<6} {'Dur':>6} {'Segs':>5} {'Cov':>5} {'Fixes'}\n")
        f.write("-" * 80 + "\n")
        for r in all_reports:
            status = "OK" if r["ok"] else "FAIL"
            f.write(
                f"{r['file_id']:<30} {status:<6} "
                f"{r.get('audio_dur','?'):>6} "
                f"{r.get('n_segments','?'):>5} "
                f"{r.get('coverage','?'):>5}  "
                f"{r.get('fix_summary','')}\n"
            )
            for iss in r.get("issues", []):
                f.write(f"  ERR: {iss}\n")
        f.write(f"\nTrain: {sorted(train_ids)}\n")
        f.write(f"Val:   {sorted(val_ids)}\n")

    print(f"\n{'='*55}")
    print(f"Good: {len(good_ids)}/{len(wav_files)}")
    print(f"Train: {len(train_ids)}  |  Val: {len(val_ids)}")
    print(f"Splits: {split_dir}/train.txt  and  val.txt")
    print(f"Report: {args.report}")

    if bad_ids:
        print(f"\n[WARNING] {len(bad_ids)} file(s) still failed after fixes:")
        for fid in bad_ids:
            r = next(r for r in all_reports if r["file_id"] == fid)
            for iss in r.get("issues", []):
                print(f"  {fid}: {iss}")


if __name__ == "__main__":
    main()