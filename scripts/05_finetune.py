"""
05_finetune.py  (v5 - correct PyanNet freeze + pre-loaded audio cache)
-----------------------------------------------------------------------
Two key fixes from v4:
  1. pyannote/segmentation-3.0 uses PyanNet (SincNet+LSTM), NOT WavLM.
     Freeze strategy: sincnet (feature extractor) + lstm layers.
     Keep trainable: linear projection + classifier + activation.

  2. AudioDecoder is broken on Windows (torchcodec issue).
     Fix: pre-load all WAV files as tensors into a dict cache,
     then patch model.audio.crop() to read from cache.

Usage:
    python scripts/05_finetune.py \
        --wav_dir       data/audio_wav \
        --rttm_dir      data/rttm \
        --split_dir     data/splits \
        --output_dir    models/segmentation_finetuned \
        --hf_token      hf_YOUR_TOKEN \
        --epochs        20 \
        --batch_size    32 \
        --lr            1e-4 \
        --freeze_layers 2 \
        --num_workers   0
"""

import argparse
import os
import sys
import types
from pathlib import Path

import torch
import torchaudio
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    ModelCheckpoint, EarlyStopping, BaseFinetuning, LearningRateMonitor
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_split(p: Path) -> list:
    return [l.strip() for l in p.read_text().splitlines() if l.strip()]


def get_duration(wav_path: Path) -> float:
    import subprocess
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path)],
        capture_output=True, text=True
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def fwd(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


# ── Audio cache (bypasses AudioDecoder / torchcodec on Windows) ───────────────

def build_audio_cache(wav_dir: Path, file_ids: list) -> dict:
    """
    Pre-load all WAV files into memory as tensors.
    Returns dict: {file_id: {"waveform": Tensor[1, T], "sample_rate": 16000}}
    """
    cache = {}
    print(f"Pre-loading {len(file_ids)} audio files into memory ...")
    for fid in file_ids:
        wav_path = wav_dir / f"{fid}.wav"
        if not wav_path.exists():
            print(f"  [WARNING] {fid}.wav not found")
            continue
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        cache[fid] = {"waveform": waveform, "sample_rate": 16000}
    print(f"  Loaded {len(cache)} files.\n")
    return cache


def patch_audio_io(model, audio_cache: dict):
    """
    Monkey-patch model.audio.crop() to read from our in-memory cache
    instead of calling AudioDecoder (which is broken on Windows).
    
    model.audio.crop(file, chunk) is called with:
      file: dict with "audio" key = path string
      chunk: pyannote.core.Segment with .start and .end in seconds
    Returns: (waveform_tensor[1, samples], sample_rate)
    """
    from pyannote.core import Segment
    import math

    original_crop = model.audio.crop

    def patched_crop(file, chunk, **kwargs):
        # Get file ID from audio path
        audio_path = file.get("audio", "")
        if isinstance(audio_path, (str, Path)):
            fid = Path(str(audio_path)).stem
        else:
            return original_crop(file, chunk, **kwargs)

        if fid not in audio_cache:
            return original_crop(file, chunk, **kwargs)

        cached = audio_cache[fid]
        waveform  = cached["waveform"]   # [1, total_samples]
        sr        = cached["sample_rate"]

        # Convert time to samples
        start_sample = max(0, math.floor(chunk.start * sr))
        end_sample   = min(waveform.shape[1], math.ceil(chunk.end * sr))

        # Pad if chunk extends past audio end
        chunk_samples = round((chunk.end - chunk.start) * sr)
        cropped = waveform[:, start_sample:end_sample]

        if cropped.shape[1] < chunk_samples:
            pad = torch.zeros(1, chunk_samples - cropped.shape[1])
            cropped = torch.cat([cropped, pad], dim=1)

        return cropped, sr

    model.audio.crop = patched_crop
    print("  Audio I/O patched (using in-memory cache — bypasses torchcodec)")


# ── Protocol builder ──────────────────────────────────────────────────────────

def build_protocol(wav_dir, rttm_dir, train_ids, val_ids, protocol_dir):
    protocol_dir.mkdir(parents=True, exist_ok=True)

    for split_name, ids in [("train", train_ids), ("val", val_ids)]:
        lst_lines, uem_lines, rttm_lines = [], [], []
        for fid in ids:
            wav_path  = wav_dir  / f"{fid}.wav"
            rttm_path = rttm_dir / f"{fid}.rttm"
            if not wav_path.exists() or not rttm_path.exists():
                print(f"  [WARNING] Skipping {fid}: file missing")
                continue
            dur = get_duration(wav_path)
            if dur <= 0:
                continue
            lst_lines.append(f"{fid}\n")
            uem_lines.append(f"{fid} 1 0.000 {dur:.3f}\n")
            with open(rttm_path) as f:
                rttm_lines.extend(l for l in f if l.strip())

        with open(protocol_dir / f"{split_name}.lst",  "w") as f: f.writelines(lst_lines)
        with open(protocol_dir / f"{split_name}.uem",  "w") as f: f.writelines(uem_lines)
        with open(protocol_dir / f"{split_name}.rttm", "w") as f: f.writelines(rttm_lines)
        print(f"  {split_name}: {len(lst_lines)} files")

    db_yml = (
        "Protocols:\n"
        "  PoliceInterviews:\n"
        "    SpeakerDiarization:\n"
        "      FineTune:\n"
        "        train:\n"
        f"          uri:        {fwd(protocol_dir / 'train.lst')}\n"
        f"          annotation: {fwd(protocol_dir / 'train.rttm')}\n"
        f"          annotated:  {fwd(protocol_dir / 'train.uem')}\n"
        "        development:\n"
        f"          uri:        {fwd(protocol_dir / 'val.lst')}\n"
        f"          annotation: {fwd(protocol_dir / 'val.rttm')}\n"
        f"          annotated:  {fwd(protocol_dir / 'val.uem')}\n"
    )
    db_path = protocol_dir / "database.yml"
    db_path.write_text(db_yml)
    print(f"  database.yml written\n")
    return db_path


# ── Freeze callback (PyanNet architecture) ────────────────────────────────────

class FreezePyanNetLayers(BaseFinetuning):
    """
    Freeze layers for PyanNet (sincnet + lstm).
    
    PyanNet architecture:
      sincnet    → SincNet feature extractor  (always freeze)
      lstm       → LSTM temporal layers       (freeze first n_freeze)
      linear     → projection layers          (always trainable)
      classifier → output head                (always trainable)
      activation → LogSoftmax                 (always trainable)
    
    With n_freeze=2: freeze sincnet + all lstm layers
    With n_freeze=1: freeze sincnet only
    With n_freeze=0: everything trainable
    """

    def __init__(self, n_freeze: int = 2):
        super().__init__()
        self.n_freeze = n_freeze

    def freeze_before_training(self, pl_module):
        if self.n_freeze == 0:
            print("\nNo layers frozen — all parameters trainable\n")
            return

        frozen = trainable = 0
        for name, param in pl_module.named_parameters():
            should_freeze = False

            # Always freeze sincnet (feature extractor)
            if name.startswith("sincnet."):
                should_freeze = True

            # Freeze lstm if n_freeze >= 2
            elif name.startswith("lstm.") and self.n_freeze >= 2:
                should_freeze = True

            if should_freeze:
                param.requires_grad = False
                frozen += param.numel()
            else:
                param.requires_grad = True
                trainable += param.numel()

        total = frozen + trainable
        print(f"\nFrozen layers: sincnet"
              + (" + lstm" if self.n_freeze >= 2 else "") + "\n"
              f"  frozen={frozen:,} ({100*frozen/total:.0f}%)  "
              f"trainable={trainable:,} ({100*trainable/total:.0f}%)\n")

    def finetune_function(self, pl_module, current_epoch, optimizer):
        pass  # No gradual unfreezing


# ── LR override ───────────────────────────────────────────────────────────────

def patch_lr(model, lr: float):
    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3
            ),
            "monitor": "loss/val", "interval": "epoch", "frequency": 1,
        }
        return [optimizer], [scheduler]

    model.configure_optimizers = types.MethodType(configure_optimizers, model)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir",       default="data/audio_wav")
    parser.add_argument("--rttm_dir",      default="data/rttm")
    parser.add_argument("--split_dir",     default="data/splits")
    parser.add_argument("--output_dir",    default="models/segmentation_finetuned")
    parser.add_argument("--protocol_dir",  default="data/protocol")
    parser.add_argument("--hf_token",      required=True)
    parser.add_argument("--epochs",        type=int,   default=20)
    parser.add_argument("--batch_size",    type=int,   default=32)
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--freeze_layers", type=int,   default=2,
                        help="1=freeze sincnet only, 2=freeze sincnet+lstm (recommended)")
    parser.add_argument("--num_workers",   type=int,   default=0)
    args = parser.parse_args()

    wav_dir      = Path(args.wav_dir)
    rttm_dir     = Path(args.rttm_dir)
    split_dir    = Path(args.split_dir)
    output_dir   = Path(args.output_dir)
    protocol_dir = Path(args.protocol_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("[WARNING] No GPU — CPU training takes ~1.5 hrs. "
              "Google Colab free T4 = ~6 min.\n")

    # ── Splits ────────────────────────────────────────────────────────────────
    train_ids = read_split(split_dir / "train.txt")
    val_ids   = read_split(split_dir / "val.txt")
    all_ids   = train_ids + val_ids
    print(f"Train: {len(train_ids)} files  |  Val: {len(val_ids)} files\n")

    # ── Pre-load audio (bypasses torchcodec on Windows) ───────────────────────
    audio_cache = build_audio_cache(wav_dir, all_ids)

    # ── Protocol ──────────────────────────────────────────────────────────────
    print("Building protocol ...")
    db_path = build_protocol(wav_dir, rttm_dir, train_ids, val_ids, protocol_dir)
    os.environ["PYANNOTE_DATABASE_CONFIG"] = fwd(db_path)

    # ── Model + task ──────────────────────────────────────────────────────────
    print("Loading pyannote/segmentation-3.0 ...")
    from pyannote.audio import Model
    from pyannote.audio.tasks import SpeakerDiarization
    from pyannote.database import registry

    registry.load_database(fwd(db_path))
    wav_dir_str = fwd(wav_dir)
    protocol = registry.get_protocol(
        "PoliceInterviews.SpeakerDiarization.FineTune",
        preprocessors={"audio": lambda f: wav_dir_str + "/" + f["uri"] + ".wav"},
    )

    task = SpeakerDiarization(
        protocol,
        duration=5.0,
        max_speakers_per_chunk=2,
        max_speakers_per_frame=2,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = Model.from_pretrained("pyannote/segmentation-3.0", token=args.hf_token)
    model.task = task

    # Patch audio I/O to use in-memory cache (fixes AudioDecoder/torchcodec)
    patch_audio_io(model, audio_cache)

    # Override learning rate
    patch_lr(model, args.lr)
    print("  Model ready.\n")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            dirpath=str(output_dir), filename="best",
            monitor="loss/val", mode="min", save_top_k=1, verbose=True,
        ),
        ModelCheckpoint(
            dirpath=str(output_dir), filename="last",
            save_last=True, verbose=False,
        ),
        FreezePyanNetLayers(n_freeze=args.freeze_layers),
        EarlyStopping(monitor="loss/val", patience=5, mode="min", verbose=True),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator=device,
        devices=1,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
        enable_progress_bar=True,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )

    print(f"Starting: {args.epochs} epochs  lr={args.lr}  "
          f"batch={args.batch_size}  freeze_layers={args.freeze_layers}\n")

    trainer.fit(model)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("Training complete.")
    ckpts = list(output_dir.glob("best*.ckpt"))
    if ckpts:
        print(f"Best checkpoint: {ckpts[0]}")
    print(f"All checkpoints in: {output_dir}/")


if __name__ == "__main__":
    main()