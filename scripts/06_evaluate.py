# """
# 06_evaluate.py  (v2 - Windows compatible, pyannote v4)
# -------------------------------------------------------
# Measures DER on the validation set:
#   1. Baseline: stock pyannote/speaker-diarization-3.0
#   2. Fine-tuned: same pipeline with best.ckpt segmentation model swapped in

# Fixes vs v1:
#   - use_auth_token -> token  (pyannote v4 API)
#   - Audio loaded via torchaudio tensor dict (bypasses torchcodec on Windows)
#   - DiarizeOutput.speaker_diarization used to extract annotation (pyannote v4)

# Usage:
#     python scripts/06_evaluate.py \
#         --wav_dir   data/audio_wav \
#         --rttm_dir  data/rttm \
#         --split_dir data/splits \
#         --ckpt_path models/segmentation_finetuned/best.ckpt \
#         --hf_token  hf_YOUR_TOKEN
# """

# import argparse
# import sys
# from pathlib import Path

# import torch
# import torchaudio


# # ── Audio loader (Windows-safe) ───────────────────────────────────────────────

# def load_audio_tensor(wav_path: Path) -> dict:
#     """Load WAV as tensor dict — bypasses torchcodec."""
#     waveform, sr = torchaudio.load(str(wav_path))
#     if sr != 16000:
#         waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
#         sr = 16000
#     if waveform.shape[0] > 1:
#         waveform = waveform.mean(dim=0, keepdim=True)
#     return {"waveform": waveform, "sample_rate": sr}


# # ── Annotation extractor (handles old + new pyannote API) ────────────────────

# def get_annotation(diarization):
#     """Extract pyannote.core.Annotation from pipeline output."""
#     if hasattr(diarization, "speaker_diarization"):
#         return diarization.speaker_diarization
#     return diarization


# # ── RTTM loader ───────────────────────────────────────────────────────────────

# def load_rttm_annotation(rttm_path: Path, file_id: str):
#     from pyannote.core import Annotation, Segment
#     ann = Annotation(uri=file_id)
#     with open(rttm_path) as f:
#         for line in f:
#             parts = line.strip().split()
#             if len(parts) < 9 or parts[0] != "SPEAKER":
#                 continue
#             start    = float(parts[3])
#             duration = float(parts[4])
#             speaker  = parts[7]
#             ann[Segment(start, start + duration)] = speaker
#     return ann


# # ── DER computation ───────────────────────────────────────────────────────────

# def compute_der(reference, hypothesis, collar: float = 0.25) -> dict:
#     from pyannote.metrics.diarization import DiarizationErrorRate
#     metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
#     metric(reference, hypothesis)
#     components = metric[:]
#     total = components.get("total", 1.0) or 1.0
#     miss  = components.get("missed detection", 0.0) / total
#     fa    = components.get("false alarm",      0.0) / total
#     conf  = components.get("confusion",        0.0) / total
#     return {"miss": miss, "fa": fa, "conf": conf, "der": miss + fa + conf}


# # ── Pipeline loaders ──────────────────────────────────────────────────────────

# def load_baseline_pipeline(hf_token: str, device):
#     from pyannote.audio import Pipeline
#     return Pipeline.from_pretrained(
#         "pyannote/speaker-diarization-3.0",
#         token=hf_token,
#     ).to(device)


# def load_finetuned_pipeline(hf_token: str, ckpt_path: Path, device):
#     from pyannote.audio import Pipeline, Model

#     pipeline = Pipeline.from_pretrained(
#         "pyannote/speaker-diarization-3.0",
#         token=hf_token,
#     ).to(device)

#     # Load checkpoint — contains both state_dict and hyper_parameters
#     ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

#     # Rebuild model from checkpoint's own hyper_parameters so classifier
#     # size matches exactly (avoids size mismatch when max_speakers changed)
#     try:
#         seg_model = Model.from_pretrained(
#             "pyannote/segmentation-3.0",
#             token=hf_token,
#         )
#         # Try loading with strict=True first
#         seg_model.load_state_dict(ckpt["state_dict"], strict=True)
#     except RuntimeError:
#         # Size mismatch — rebuild classifier to match checkpoint shape
#         # Get classifier output size from checkpoint
#         clf_weight = ckpt["state_dict"].get("classifier.weight")
#         if clf_weight is not None:
#             n_classes = clf_weight.shape[0]
#             import torch.nn as nn
#             seg_model.classifier = nn.Linear(
#                 seg_model.classifier.in_features, n_classes
#             )
#             seg_model.activation = nn.LogSoftmax(dim=-1)
#         seg_model.load_state_dict(ckpt["state_dict"], strict=False)

#     seg_model = seg_model.to(device)
#     seg_model.eval()

#     # Swap segmentation model inside pipeline
#     pipeline._segmentation.model = seg_model

#     return pipeline


# # ── Main ──────────────────────────────────────────────────────────────────────

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--wav_dir",   default="data/audio_wav")
#     parser.add_argument("--rttm_dir",  default="data/rttm")
#     parser.add_argument("--split_dir", default="data/splits")
#     parser.add_argument("--ckpt_path", default="models/segmentation_finetuned/best.ckpt")
#     parser.add_argument("--hf_token",  required=True)
#     parser.add_argument("--collar",    type=float, default=0.25)
#     parser.add_argument("--report",    default="evaluation_report.txt")
#     args = parser.parse_args()

#     wav_dir  = Path(args.wav_dir)
#     rttm_dir = Path(args.rttm_dir)
#     ckpt     = Path(args.ckpt_path)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Device: {device}")

#     # Validate checkpoint
#     if not ckpt.exists():
#         # Lightning sometimes adds -v1, -v2 suffix — find it
#         candidates = list(ckpt.parent.glob("best*.ckpt"))
#         if candidates:
#             ckpt = candidates[0]
#             print(f"Using checkpoint: {ckpt}")
#         else:
#             print(f"[ERROR] No checkpoint found in {ckpt.parent}")
#             print("  Run 05_finetune.py first.")
#             sys.exit(1)

#     # Load val file list
#     val_ids = [l.strip() for l in
#                (Path(args.split_dir) / "val.txt").read_text().splitlines()
#                if l.strip()]
#     print(f"Evaluating {len(val_ids)} val file(s)...\n")

#     # Load pipelines once (expensive)
#     print("Loading baseline pipeline ...")
#     baseline = load_baseline_pipeline(args.hf_token, device)
#     print("Loading fine-tuned pipeline ...")
#     finetuned = load_finetuned_pipeline(args.hf_token, ckpt, device)
#     print("Both pipelines ready.\n")

#     results = []

#     for i, fid in enumerate(val_ids, 1):
#         wav_path  = wav_dir  / f"{fid}.wav"
#         rttm_path = rttm_dir / f"{fid}.rttm"

#         if not wav_path.exists() or not rttm_path.exists():
#             print(f"[{i:02d}/{len(val_ids)}] {fid}: missing file — skipped")
#             continue

#         reference = load_rttm_annotation(rttm_path, fid)

#         # Load audio as tensor (Windows-safe)
#         audio_input = load_audio_tensor(wav_path)

#         print(f"[{i:02d}/{len(val_ids)}] {fid}")

#         # Baseline
#         print(f"  Baseline  ...", end=" ", flush=True)
#         hyp_base = get_annotation(baseline(audio_input))
#         der_base = compute_der(reference, hyp_base, args.collar)
#         print(f"DER={der_base['der']:.1%}  "
#               f"(miss={der_base['miss']:.1%} fa={der_base['fa']:.1%} "
#               f"conf={der_base['conf']:.1%})")

#         # Fine-tuned
#         print(f"  Fine-tuned...", end=" ", flush=True)
#         hyp_ft = get_annotation(finetuned(audio_input))
#         der_ft = compute_der(reference, hyp_ft, args.collar)
#         print(f"DER={der_ft['der']:.1%}  "
#               f"(miss={der_ft['miss']:.1%} fa={der_ft['fa']:.1%} "
#               f"conf={der_ft['conf']:.1%})")

#         delta  = der_ft["der"] - der_base["der"]
#         symbol = "↑ improved" if delta < -0.005 else ("↓ worse" if delta > 0.005 else "~ same")
#         print(f"  Delta: {delta:+.1%}  {symbol}\n")

#         results.append({
#             "file_id":   fid,
#             "base_der":  der_base["der"],
#             "ft_der":    der_ft["der"],
#             "delta":     delta,
#             "base_miss": der_base["miss"], "base_fa": der_base["fa"], "base_conf": der_base["conf"],
#             "ft_miss":   der_ft["miss"],   "ft_fa":   der_ft["fa"],   "ft_conf":   der_ft["conf"],
#         })

#     if not results:
#         print("[ERROR] No results computed.")
#         sys.exit(1)

#     # ── Summary table ─────────────────────────────────────────────────────────
#     avg_base  = sum(r["base_der"] for r in results) / len(results)
#     avg_ft    = sum(r["ft_der"]   for r in results) / len(results)
#     avg_delta = avg_ft - avg_base
#     n_improved = sum(1 for r in results if r["delta"] < -0.005)
#     rel_reduction = (avg_base - avg_ft) / avg_base if avg_base > 0 else 0

#     print("=" * 62)
#     print(f"{'RESULTS SUMMARY':^62}")
#     print("=" * 62)
#     print(f"{'File':<25} {'Baseline':>10} {'Fine-tuned':>11} {'Delta':>8}")
#     print("-" * 62)
#     for r in results:
#         sym = "↑" if r["delta"] < -0.005 else ("↓" if r["delta"] > 0.005 else "~")
#         print(f"{r['file_id']:<25} {r['base_der']:>9.1%} {r['ft_der']:>10.1%} "
#               f"{r['delta']:>+7.1%} {sym}")
#     print("-" * 62)
#     print(f"{'AVERAGE':<25} {avg_base:>9.1%} {avg_ft:>10.1%} {avg_delta:>+7.1%}")
#     print("=" * 62)
#     print(f"Files improved: {n_improved}/{len(results)}")
#     print(f"Relative DER reduction: {rel_reduction:.1%}")

#     # ── Write report ──────────────────────────────────────────────────────────
#     with open(args.report, "w") as f:
#         f.write(f"Evaluation Report — Baseline vs Fine-tuned\n")
#         f.write(f"Checkpoint: {ckpt}\n")
#         f.write(f"Collar: {args.collar}s  |  Val files: {len(results)}\n\n")
#         f.write(f"{'File':<25} {'Base DER':>10} {'FT DER':>8} {'Delta':>8} "
#                 f"{'B.Miss':>8} {'B.FA':>6} {'B.Conf':>8} "
#                 f"{'FT.Miss':>8} {'FT.FA':>6} {'FT.Conf':>8}\n")
#         f.write("-" * 100 + "\n")
#         for r in results:
#             f.write(
#                 f"{r['file_id']:<25} {r['base_der']:>9.1%} {r['ft_der']:>7.1%} "
#                 f"{r['delta']:>+7.1%}  "
#                 f"{r['base_miss']:>7.1%} {r['base_fa']:>5.1%} {r['base_conf']:>7.1%}  "
#                 f"{r['ft_miss']:>7.1%} {r['ft_fa']:>5.1%} {r['ft_conf']:>7.1%}\n"
#             )
#         f.write("-" * 100 + "\n")
#         f.write(f"{'AVERAGE':<25} {avg_base:>9.1%} {avg_ft:>7.1%} {avg_delta:>+7.1%}\n\n")
#         f.write(f"Files improved: {n_improved}/{len(results)}\n")
#         f.write(f"Relative DER reduction: {rel_reduction:.1%}\n")

#     print(f"\nReport written to: {args.report}")


# if __name__ == "__main__":
#     main()

"""
06_evaluate_full.py
-------------------
Evaluates both the baseline and fine-tuned Pyannote pipeline on ALL files
(train + val), giving three views:
  1. Train set  — files the model was trained on
  2. Val set    — files the model never saw (honest performance)
  3. All files  — combined picture

Also runs an overfitting check and writes a CSV for Excel analysis.

Usage:
    python scripts/06_evaluate_full.py \
        --wav_dir    data/audio_wav \
        --rttm_dir   data/rttm \
        --split_dir  data/splits \
        --ckpt_path  models/segmentation_finetuned/best.ckpt \
        --hf_token   hf_YOUR_TOKEN

Outputs:
    evaluation_report_full.txt   — human-readable full report
    evaluation_results.csv       — Excel-friendly per-file numbers
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
import torchaudio


# ── Audio loader ──────────────────────────────────────────────────────────────

def load_audio_tensor(wav_path: Path) -> dict:
    """Load WAV as tensor dict — bypasses torchcodec on Windows."""
    waveform, sr = torchaudio.load(str(wav_path))
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        sr = 16000
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return {"waveform": waveform, "sample_rate": sr}


def preload_all_audio(wav_dir: Path, file_ids: list) -> dict:
    """Pre-load all WAV files into memory as tensors."""
    cache = {}
    print(f"Pre-loading {len(file_ids)} audio files ...")
    for fid in file_ids:
        wav_path = wav_dir / f"{fid}.wav"
        if not wav_path.exists():
            print(f"  [WARNING] {fid}.wav not found — skipping")
            continue
        cache[fid] = load_audio_tensor(wav_path)
    print(f"  {len(cache)} files loaded.\n")
    return cache


# ── Annotation helpers ────────────────────────────────────────────────────────

def get_annotation(diarization):
    """Extract Annotation from DiarizeOutput (v4) or return directly (v3)."""
    if hasattr(diarization, "speaker_diarization"):
        return diarization.speaker_diarization
    return diarization


def load_rttm_annotation(rttm_path: Path, file_id: str):
    from pyannote.core import Annotation, Segment
    ann = Annotation(uri=file_id)
    with open(rttm_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9 or parts[0] != "SPEAKER":
                continue
            start    = float(parts[3])
            duration = float(parts[4])
            speaker  = parts[7]
            ann[Segment(start, start + duration)] = speaker
    return ann


# ── DER computation ───────────────────────────────────────────────────────────

def compute_der(reference, hypothesis, collar: float = 0.25) -> dict:
    from pyannote.metrics.diarization import DiarizationErrorRate
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    metric(reference, hypothesis)
    components = metric[:]
    total = components.get("total", 1.0) or 1.0
    miss  = components.get("missed detection", 0.0) / total
    fa    = components.get("false alarm",      0.0) / total
    conf  = components.get("confusion",        0.0) / total
    return {"miss": miss, "fa": fa, "conf": conf, "der": miss + fa + conf}


# ── Pipeline loaders ──────────────────────────────────────────────────────────

def load_baseline_pipeline(hf_token: str, device):
    from pyannote.audio import Pipeline
    print("  Loading baseline (pyannote/speaker-diarization-3.0) ...")
    p = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.0",
        token=hf_token,
    ).to(device)
    print("  Baseline ready.")
    return p


def load_finetuned_pipeline(hf_token: str, ckpt_path: Path, device):
    from pyannote.audio import Pipeline, Model
    import torch.nn as nn

    print(f"  Loading fine-tuned pipeline from {ckpt_path.name} ...")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.0",
        token=hf_token,
    ).to(device)

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    seg_model = Model.from_pretrained(
        "pyannote/segmentation-3.0",
        token=hf_token,
    )

    # Handle classifier size mismatch (fine-tuned with max_speakers=2 → 4 classes)
    try:
        seg_model.load_state_dict(ckpt["state_dict"], strict=True)
    except RuntimeError:
        clf_weight = ckpt["state_dict"].get("classifier.weight")
        if clf_weight is not None:
            n_classes = clf_weight.shape[0]
            seg_model.classifier = nn.Linear(
                seg_model.classifier.in_features, n_classes
            )
            seg_model.activation = nn.LogSoftmax(dim=-1)
        seg_model.load_state_dict(ckpt["state_dict"], strict=False)

    seg_model = seg_model.to(device)
    seg_model.eval()
    pipeline._segmentation.model = seg_model

    print("  Fine-tuned pipeline ready.\n")
    return pipeline


# ── Reporting helpers ─────────────────────────────────────────────────────────

def avg(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


def print_table(results: list, title: str):
    """Print a formatted DER comparison table for a list of result dicts."""
    if not results:
        print(f"  (no files in {title})\n")
        return

    print(f"\n{'='*68}")
    print(f"  {title}")
    print(f"{'='*68}")
    print(f"  {'File':<25} {'Baseline':>10} {'Fine-tuned':>11} {'Delta':>8}  {'':>5}")
    print(f"  {'-'*60}")

    for r in results:
        sym = "↑" if r["delta"] < -0.005 else ("↓" if r["delta"] > 0.005 else "~")
        print(
            f"  {r['file_id']:<25} {r['base_der']:>9.1%} "
            f"{r['ft_der']:>10.1%} {r['delta']:>+7.1%}  {sym}"
        )

    print(f"  {'-'*60}")
    avg_base  = avg([r["base_der"] for r in results])
    avg_ft    = avg([r["ft_der"]   for r in results])
    avg_delta = avg_ft - avg_base
    n_imp     = sum(1 for r in results if r["delta"] < -0.005)
    rel       = (avg_base - avg_ft) / avg_base * 100 if avg_base > 0 else 0

    print(f"  {'AVERAGE':<25} {avg_base:>9.1%} {avg_ft:>10.1%} {avg_delta:>+7.1%}")
    print(f"  Files improved: {n_imp}/{len(results)}")
    print(f"  Relative DER reduction: {rel:.1f}%")
    print(f"{'='*68}\n")

    return avg_base, avg_ft, avg_delta


def overfitting_check(train_results: list, val_results: list):
    """Print an overfitting diagnosis."""
    if not train_results or not val_results:
        return

    train_imp = avg([r["base_der"] for r in train_results]) - \
                avg([r["ft_der"]   for r in train_results])
    val_imp   = avg([r["base_der"] for r in val_results]) - \
                avg([r["ft_der"]   for r in val_results])
    gap = train_imp - val_imp

    print(f"{'='*68}")
    print(f"  OVERFITTING CHECK")
    print(f"{'='*68}")
    print(f"  Train set improvement : {train_imp:+.1%}")
    print(f"  Val set improvement   : {val_imp:+.1%}")
    print(f"  Gap (train - val)     : {gap:.1%}")
    print()

    if gap < 0.02:
        verdict = "HEALTHY — model generalised well. Similar improvement on seen and unseen files."
    elif gap < 0.05:
        verdict = "MILD OVERFIT — slight gap between train and val improvement. Acceptable for this dataset size."
    elif gap < 0.10:
        verdict = "MODERATE OVERFIT — model improved more on training files. Consider fewer epochs or more data."
    else:
        verdict = "SIGNIFICANT OVERFIT — large gap. Model memorised training files. Reduce epochs or add regularisation."

    print(f"  Verdict: {verdict}")
    print(f"{'='*68}\n")


# ── Write report files ────────────────────────────────────────────────────────

def write_csv(all_results: list, csv_path: Path):
    fieldnames = [
        "file_id", "split",
        "base_der", "ft_der", "delta",
        "base_miss", "base_fa", "base_conf",
        "ft_miss",   "ft_fa",   "ft_conf",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: f"{r[k]:.4f}" if isinstance(r[k], float)
                             else r[k] for k in fieldnames})
    print(f"CSV saved: {csv_path}")


def write_text_report(
    all_results, train_results, val_results,
    report_path: Path, ckpt_path: Path, collar: float
):
    lines = []
    lines.append("Evaluation Report — Baseline vs Fine-tuned (All Files)")
    lines.append(f"Checkpoint : {ckpt_path}")
    lines.append(f"Collar     : {collar}s")
    lines.append(f"Total files: {len(all_results)}  "
                 f"(train={len(train_results)}  val={len(val_results)})\n")

    for group_name, group in [
        ("TRAIN SET", train_results),
        ("VAL SET",   val_results),
        ("ALL FILES", all_results),
    ]:
        if not group:
            continue
        lines.append(f"=== {group_name} ===")
        lines.append(f"{'File':<25} {'Split':<6} {'Base':>8} {'FT':>8} "
                     f"{'Delta':>8} {'B.Miss':>8} {'B.FA':>6} {'B.Conf':>8} "
                     f"{'FT.Miss':>8} {'FT.FA':>6} {'FT.Conf':>8}")
        lines.append("-" * 105)
        for r in group:
            lines.append(
                f"{r['file_id']:<25} {r['split']:<6} "
                f"{r['base_der']:>7.1%} {r['ft_der']:>7.1%} {r['delta']:>+7.1%}  "
                f"{r['base_miss']:>7.1%} {r['base_fa']:>5.1%} {r['base_conf']:>7.1%}  "
                f"{r['ft_miss']:>7.1%} {r['ft_fa']:>5.1%} {r['ft_conf']:>7.1%}"
            )
        avg_base  = avg([r["base_der"] for r in group])
        avg_ft    = avg([r["ft_der"]   for r in group])
        avg_delta = avg_ft - avg_base
        rel       = (avg_base - avg_ft) / avg_base * 100 if avg_base > 0 else 0
        lines.append("-" * 105)
        lines.append(f"{'AVERAGE':<25} {'':6} {avg_base:>7.1%} {avg_ft:>7.1%} {avg_delta:>+7.1%}")
        lines.append(f"Relative DER reduction: {rel:.1f}%\n")

    report_path.write_text("\n".join(lines))
    print(f"Report saved: {report_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate baseline vs fine-tuned Pyannote on all files"
    )
    parser.add_argument("--wav_dir",   default="data/audio_wav")
    parser.add_argument("--rttm_dir",  default="data/rttm")
    parser.add_argument("--split_dir", default="data/splits")
    parser.add_argument("--ckpt_path", default="models/segmentation_finetuned/best.ckpt")
    parser.add_argument("--hf_token",  required=True)
    parser.add_argument("--collar",    type=float, default=0.25)
    parser.add_argument("--report",    default="evaluation_report_full.txt")
    parser.add_argument("--csv",       default="evaluation_results.csv")
    args = parser.parse_args()

    wav_dir   = Path(args.wav_dir)
    rttm_dir  = Path(args.rttm_dir)
    ckpt      = Path(args.ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Find checkpoint ───────────────────────────────────────────────────────
    if not ckpt.exists():
        candidates = sorted(ckpt.parent.glob("best*.ckpt"))
        if candidates:
            ckpt = candidates[0]
            print(f"Using checkpoint: {ckpt}\n")
        else:
            print(f"[ERROR] No checkpoint found in {ckpt.parent}")
            sys.exit(1)

    # ── Read splits ───────────────────────────────────────────────────────────
    split_dir = Path(args.split_dir)
    train_ids = [l.strip() for l in
                 (split_dir / "train.txt").read_text().splitlines() if l.strip()]
    val_ids   = [l.strip() for l in
                 (split_dir / "val.txt").read_text().splitlines()   if l.strip()]
    all_ids   = train_ids + val_ids
    id_to_split = {fid: "train" for fid in train_ids}
    id_to_split.update({fid: "val" for fid in val_ids})

    print(f"Files: {len(all_ids)} total  "
          f"({len(train_ids)} train + {len(val_ids)} val)\n")

    # ── Pre-load all audio ────────────────────────────────────────────────────
    audio_cache = preload_all_audio(wav_dir, all_ids)

    # ── Load pipelines ────────────────────────────────────────────────────────
    print("Loading pipelines ...")
    baseline  = load_baseline_pipeline(args.hf_token, device)
    finetuned = load_finetuned_pipeline(args.hf_token, ckpt, device)

    # ── Evaluate every file ───────────────────────────────────────────────────
    all_results   = []
    train_results = []
    val_results   = []
    skipped       = []

    total = len(all_ids)
    for i, fid in enumerate(all_ids, 1):
        rttm_path = rttm_dir / f"{fid}.rttm"
        split     = id_to_split.get(fid, "unknown")

        if fid not in audio_cache:
            print(f"[{i:02d}/{total}] {fid} ({split}) — audio missing, skipped")
            skipped.append(fid)
            continue
        if not rttm_path.exists():
            print(f"[{i:02d}/{total}] {fid} ({split}) — RTTM missing, skipped")
            skipped.append(fid)
            continue

        reference   = load_rttm_annotation(rttm_path, fid)
        audio_input = audio_cache[fid]

        print(f"[{i:02d}/{total}] {fid} ({split})")

        # Baseline
        print(f"  Baseline   ...", end=" ", flush=True)
        hyp_base = get_annotation(baseline(audio_input))
        der_base = compute_der(reference, hyp_base, args.collar)
        print(f"DER={der_base['der']:.1%}")

        # Fine-tuned
        print(f"  Fine-tuned ...", end=" ", flush=True)
        hyp_ft = get_annotation(finetuned(audio_input))
        der_ft = compute_der(reference, hyp_ft, args.collar)
        print(f"DER={der_ft['der']:.1%}")

        delta  = der_ft["der"] - der_base["der"]
        sym    = "↑" if delta < -0.005 else ("↓" if delta > 0.005 else "~")
        print(f"  Delta: {delta:+.1%} {sym}\n")

        result = {
            "file_id":   fid,
            "split":     split,
            "base_der":  der_base["der"],
            "ft_der":    der_ft["der"],
            "delta":     delta,
            "base_miss": der_base["miss"],
            "base_fa":   der_base["fa"],
            "base_conf": der_base["conf"],
            "ft_miss":   der_ft["miss"],
            "ft_fa":     der_ft["fa"],
            "ft_conf":   der_ft["conf"],
        }

        all_results.append(result)
        if split == "train":
            train_results.append(result)
        elif split == "val":
            val_results.append(result)

    if not all_results:
        print("[ERROR] No results computed.")
        sys.exit(1)

    # ── Print tables ──────────────────────────────────────────────────────────
    print_table(train_results, f"TRAIN SET — {len(train_results)} files (model has seen these)")
    print_table(val_results,   f"VAL SET   — {len(val_results)} files (model never seen these)")
    print_table(all_results,   f"ALL FILES — {len(all_results)} files combined")

    # ── Overfitting check ─────────────────────────────────────────────────────
    overfitting_check(train_results, val_results)

    # ── Save outputs ──────────────────────────────────────────────────────────
    write_csv(all_results, Path(args.csv))
    write_text_report(
        all_results, train_results, val_results,
        Path(args.report), ckpt, args.collar
    )

    if skipped:
        print(f"\n[WARNING] {len(skipped)} file(s) skipped: {skipped}")


if __name__ == "__main__":
    main()