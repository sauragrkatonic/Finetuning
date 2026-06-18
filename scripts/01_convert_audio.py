"""
01_convert_audio.py
-------------------
Converts all audio files (mp3, mp4, wav, m4a) to 16 kHz mono WAV.
Pyannote.audio requires exactly this format.

Usage:
    python 01_convert_audio.py --input_dir data/audio_raw --output_dir data/audio_wav

Output:
    data/audio_wav/<stem>.wav  for every file found in input_dir
    conversion_report.txt      summary of successes / failures
"""

import argparse
import subprocess
import sys
from pathlib import Path


SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg"}
TARGET_SR = 16000
TARGET_CHANNELS = 1


def convert_file(src: Path, dst: Path) -> tuple[bool, str]:
    """
    Convert a single audio file to 16 kHz mono WAV using ffmpeg.
    Returns (success, message).
    """
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",                        # overwrite without asking
        "-i", str(src),
        "-ar", str(TARGET_SR),       # resample to 16 kHz
        "-ac", str(TARGET_CHANNELS), # mix down to mono
        "-sample_fmt", "s16",        # 16-bit PCM (standard WAV)
        str(dst),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        # ffmpeg writes errors to stderr
        error_lines = [l for l in result.stderr.splitlines() if "Error" in l or "error" in l]
        msg = error_lines[-1] if error_lines else result.stderr.splitlines()[-1]
        return False, msg

    # Verify output exists and is non-empty
    if not dst.exists() or dst.stat().st_size < 1000:
        return False, "Output file missing or suspiciously small"

    size_mb = dst.stat().st_size / 1_048_576
    return True, f"OK  ({size_mb:.1f} MB)"


def get_duration(wav_path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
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


def main():
    parser = argparse.ArgumentParser(description="Convert audio files to 16 kHz mono WAV")
    parser.add_argument("--input_dir",  default="data/audio_raw",
                        help="Folder containing raw audio files")
    parser.add_argument("--output_dir", default="data/audio_wav",
                        help="Folder to write converted WAV files")
    parser.add_argument("--report",     default="conversion_report.txt",
                        help="Path to write the conversion report")
    args = parser.parse_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all supported audio files
    src_files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not src_files:
        print(f"[ERROR] No supported audio files found in {input_dir}")
        print(f"        Supported extensions: {SUPPORTED_EXTENSIONS}")
        sys.exit(1)

    print(f"Found {len(src_files)} audio file(s) in {input_dir}\n")

    results = []
    ok_count = 0

    for i, src in enumerate(src_files, 1):
        dst = output_dir / (src.stem + ".wav")
        already_converted = (
            dst.exists()
            and src.suffix.lower() == ".wav"
            and dst.stat().st_size == src.stat().st_size
        )

        if dst.exists() and not already_converted:
            print(f"[{i:02d}/{len(src_files)}] Skipping {src.name} (already converted)")
            results.append((src.name, True, "Skipped (already exists)"))
            ok_count += 1
            continue

        print(f"[{i:02d}/{len(src_files)}] Converting {src.name} ...", end=" ", flush=True)
        success, msg = convert_file(src, dst)

        if success:
            duration = get_duration(dst)
            full_msg = f"{msg}  duration={duration:.1f}s"
            print(full_msg)
            ok_count += 1
        else:
            print(f"FAILED: {msg}")

        results.append((src.name, success, msg))

    # Write report
    report_path = Path(args.report)
    with open(report_path, "w") as f:
        f.write(f"Conversion report\n")
        f.write(f"Input dir : {input_dir.resolve()}\n")
        f.write(f"Output dir: {output_dir.resolve()}\n")
        f.write(f"Total     : {len(src_files)}  OK: {ok_count}  Failed: {len(src_files)-ok_count}\n")
        f.write("-" * 70 + "\n")
        for name, success, msg in results:
            status = "OK  " if success else "FAIL"
            f.write(f"{status}  {name:<40}  {msg}\n")

    print(f"\n{'='*50}")
    print(f"Done.  {ok_count}/{len(src_files)} converted successfully.")
    print(f"Report written to: {report_path}")

    if ok_count < len(src_files):
        print("\n[WARNING] Some files failed. Check conversion_report.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()