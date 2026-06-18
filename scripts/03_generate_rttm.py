"""
03_generate_rttm.py  (v3 - handles new DiarizeOutput API)
----------------------------------------------------------
Generates RTTM ground-truth files by:
  1. Loading audio via torchaudio (Windows-safe, no torchcodec)
  2. Running Pyannote diarization
  3. Extracting segments from DiarizeOutput (new API) or Annotation (old API)
  4. Aligning predicted speaker order with ground-truth initials from docx
  5. Writing corrected .rttm files

Usage:
    python scripts/03_generate_rttm.py \
        --wav_dir    data/audio_wav \
        --parsed_dir data/parsed \
        --rttm_dir   data/rttm \
        --hf_token   hf_YOUR_TOKEN
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torchaudio


# ── Audio loader ──────────────────────────────────────────────────────────────

def load_audio_tensor(wav_path: Path) -> dict:
    """Load WAV as tensor dict — bypasses torchcodec on Windows."""
    waveform, sample_rate = torchaudio.load(str(wav_path))
    if sample_rate != 16000:
        waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
        sample_rate = 16000
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return {"waveform": waveform, "sample_rate": sample_rate}


# ── Diarization output extraction ─────────────────────────────────────────────

def extract_segments(diarization) -> list:
    """
    Extract (start, end, speaker) segments from whatever pyannote returns.
    Handles both:
      - Old API: pyannote.core.Annotation  (has .itertracks directly)
      - New API: DiarizeOutput dataclass    (has .speaker_diarization attribute)
    """
    # New API: DiarizeOutput wraps the annotation
    if hasattr(diarization, "speaker_diarization"):
        annotation = diarization.speaker_diarization
    else:
        # Old API: the object itself is the annotation
        annotation = diarization

    segments = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        segments.append({
            "start":   round(turn.start, 3),
            "end":     round(turn.end,   3),
            "speaker": speaker,
        })
    return sorted(segments, key=lambda x: x["start"])


# ── RTTM writer ───────────────────────────────────────────────────────────────

def write_rttm(segments: list, file_id: str, out_path: Path):
    with open(out_path, "w") as f:
        for seg in segments:
            duration = seg["end"] - seg["start"]
            if duration <= 0:
                continue
            f.write(
                f"SPEAKER {file_id} 1 "
                f"{seg['start']:.3f} {duration:.3f} "
                f"<NA> <NA> {seg['speaker']} <NA> <NA>\n"
            )


# ── Speaker alignment ─────────────────────────────────────────────────────────

def align_speakers(pred_segments: list, gt_turns: list) -> tuple:
    """
    Map pyannote SPEAKER_00/01 labels to ground-truth initials.
    Uses first-occurrence order — works well for structured 2-speaker interviews.
    """
    if not pred_segments or not gt_turns:
        return pred_segments, {}

    def first_occurrence_order(seq):
        seen, out = set(), []
        for s in seq:
            if s not in seen:
                out.append(s)
                seen.add(s)
        return out

    pred_speakers = first_occurrence_order(s["speaker"] for s in pred_segments)
    gt_speakers   = first_occurrence_order(t["speaker"] for t in gt_turns)

    speaker_map = {}
    for i, ps in enumerate(pred_speakers):
        if i < len(gt_speakers):
            speaker_map[ps] = gt_speakers[i]
        else:
            speaker_map[ps] = ps  # fallback: keep original label

    relabeled = [
        {**seg, "speaker": speaker_map.get(seg["speaker"], seg["speaker"])}
        for seg in pred_segments
    ]
    return relabeled, speaker_map


# ── Per-file processing ───────────────────────────────────────────────────────

def process_file(wav_path: Path, parsed_path: Path, rttm_dir: Path, pipeline) -> dict:
    file_id = wav_path.stem

    with open(parsed_path, encoding="utf-8") as f:
        parsed = json.load(f)
    gt_turns = parsed["turns"]

    # Load audio as tensor (Windows-safe)
    audio_input = load_audio_tensor(wav_path)

    # Run Pyannote diarization
    diarization = pipeline(audio_input)

    # Extract segments — works with both old and new pyannote API
    pred_segments = extract_segments(diarization)

    if not pred_segments:
        raise ValueError("Pyannote returned zero segments — check audio quality")

    # Align pyannote speaker labels → ground-truth initials
    relabeled, speaker_map = align_speakers(pred_segments, gt_turns)

    # Write RTTM
    rttm_path = rttm_dir / f"{file_id}.rttm"
    write_rttm(relabeled, file_id, rttm_path)

    total_dur = max(s["end"] for s in pred_segments)
    return {
        "file_id":        file_id,
        "success":        True,
        "pred_segments":  len(pred_segments),
        "gt_turns":       len(gt_turns),
        "speaker_map":    speaker_map,
        "total_duration": round(total_dur, 1),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir",    default="data/audio_wav")
    parser.add_argument("--parsed_dir", default="data/parsed")
    parser.add_argument("--rttm_dir",   default="data/rttm")
    parser.add_argument("--hf_token",   required=True)
    parser.add_argument("--report",     default="alignment_report.txt")
    args = parser.parse_args()

    wav_dir    = Path(args.wav_dir)
    parsed_dir = Path(args.parsed_dir)
    rttm_dir   = Path(args.rttm_dir)
    rttm_dir.mkdir(parents=True, exist_ok=True)

    # ── Load pipeline ─────────────────────────────────────────────────────────
    print("Loading Pyannote speaker-diarization-3.0 ...")
    from pyannote.audio import Pipeline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.0",
        token=args.hf_token,
    ).to(device)
    print("  Pipeline loaded.\n")

    # ── Collect file pairs ────────────────────────────────────────────────────
    wav_files = sorted(wav_dir.glob("*.wav"))
    if not wav_files:
        print(f"[ERROR] No .wav files found in {wav_dir}")
        sys.exit(1)

    pairs, missing = [], []
    for wav in wav_files:
        parsed = parsed_dir / f"{wav.stem}.json"
        if parsed.exists():
            pairs.append((wav, parsed))
        else:
            missing.append(wav.name)

    if missing:
        print(f"[WARNING] No parsed JSON found for: {missing}\n")

    print(f"Processing {len(pairs)} file(s)...\n")

    reports  = []
    ok       = 0
    errors   = []

    for i, (wav_path, parsed_path) in enumerate(pairs, 1):
        print(f"[{i:02d}/{len(pairs)}] {wav_path.name} ...", end=" ", flush=True)
        try:
            report = process_file(wav_path, parsed_path, rttm_dir, pipeline)
            print(
                f"OK  segs={report['pred_segments']:3d}  "
                f"gt={report['gt_turns']:3d}  "
                f"dur={report['total_duration']:.0f}s  "
                f"map={report['speaker_map']}"
            )
            reports.append(report)
            ok += 1
        except Exception as e:
            import traceback
            print(f"FAILED: {e}")
            traceback.print_exc()
            errors.append((wav_path.name, str(e)))
            reports.append({"file_id": wav_path.stem, "success": False, "error": str(e)})

    # ── Write report ──────────────────────────────────────────────────────────
    with open(args.report, "w") as f:
        f.write(f"Alignment report\nFiles: {len(pairs)}  OK: {ok}  Failed: {len(errors)}\n")
        f.write("-" * 70 + "\n")
        for r in reports:
            if r.get("success"):
                f.write(
                    f"OK    {r['file_id']:<30}  segs={r['pred_segments']:3d}  "
                    f"gt={r['gt_turns']:3d}  dur={r['total_duration']:.0f}s  "
                    f"map={r['speaker_map']}\n"
                )
            else:
                f.write(f"FAIL  {r['file_id']:<30}  {r.get('error','')}\n")

    print(f"\n{'='*50}")
    print(f"Done. {ok}/{len(pairs)} RTTM files written to {rttm_dir}/")
    print(f"Report: {args.report}")

    if errors:
        print(f"\n[WARNING] {len(errors)} file(s) failed — check {args.report}")


if __name__ == "__main__":
    main()