"""
02_parse_docx.py  (v3)
----------------------
Parses NZ Police interview .docx transcripts.

Handles two document types found in this dataset:
  Type 1 — Police interview (Axon_*.docx):
    Speaker key is embedded as early tab-separated turns before dialogue starts,
    e.g.  "YM\tConstable Yerevan MORGAN\tInterviewer"
    Then normal turns follow.

  Type 2 — Phone call transcript (Audio *.docx):
    Speaker key lines at top like "R\tRhodes\tCaller"
    Then normal turns follow.

Both types use:
  - Timestamps as plain paragraphs: "00:00:00 - Recording commences"
  - Speaker turns: INITIALS + TAB + text

Usage:
    python scripts/02_parse_docx.py --docx_dir data/docx --output_dir data/parsed
"""

import argparse
import json
import re
import sys
from pathlib import Path

import docx

# ── Regex patterns ────────────────────────────────────────────────────────────

RE_TIMESTAMP = re.compile(r'^(\d{2}:\d{2}:\d{2})')

# Tab-separated turn:  INITIALS <TAB> text
RE_TURN = re.compile(r'^([A-Z]{1,4})\t(.+)$', re.DOTALL)

# Speaker key line: INITIALS <TAB> Name <TAB> Role
# e.g. "YM\tConstable Yerevan MORGAN\tInterviewer"
# e.g. "R\tRhodes\tCaller"
# e.g. "A\tAndy\tCall Receiver Audio A"
RE_KEY_LINE = re.compile(r'^([A-Z]{1,4})\t([^\t]+)\t([^\t]+)$')

# A line that looks like real dialogue (not a key entry):
# has lowercase letters, or punctuation typical of speech
RE_LOOKS_LIKE_SPEECH = re.compile(r"[a-z,\.!\?'…]")


def is_key_line(initials: str, text: str) -> tuple[bool, str, str]:
    """
    Decide if a tab-separated paragraph is a speaker key entry or real dialogue.

    Key entries look like:   "Constable Yerevan MORGAN\tInterviewer"
                             "Rhodes\tCaller"
    Dialogue looks like:     "Right, I'm, um, Constable Yerevan MORGAN..."

    Returns (is_key, name, role).
    """
    # Check if the text portion itself contains another tab (key has 2 tabs total)
    if '\t' in text:
        parts = text.split('\t', 1)
        name = parts[0].strip()
        role = parts[1].strip()
        # Name part should not contain sentence punctuation
        if not RE_LOOKS_LIKE_SPEECH.search(name) or name[0].isupper():
            # Extra check: name should be short (< 50 chars) and mostly title-case
            if len(name) < 50:
                return True, name, role
    return False, '', ''


def parse_file(docx_path: Path) -> dict:
    doc = docx.Document(str(docx_path))
    file_id = docx_path.stem

    turns = []
    timestamps = []
    speakers = {}          # initials -> name
    current_timestamp = None
    key_section_done = False   # True once we've passed the header key lines

    for para in doc.paragraphs:
        text = para.text

        # Skip empty lines
        if not text.strip():
            continue

        # Check for timestamp line
        ts_match = RE_TIMESTAMP.match(text.strip())
        if ts_match:
            current_timestamp = ts_match.group(1)
            timestamps.append(current_timestamp)
            key_section_done = True  # timestamps mark end of header
            continue

        # Check for tab-separated line
        turn_match = RE_TURN.match(text)
        if turn_match:
            initials = turn_match.group(1)
            rest     = turn_match.group(2).strip()

            # Try to interpret as a speaker key line (header section)
            if not key_section_done:
                is_key, name, role = is_key_line(initials, rest)
                if is_key:
                    speakers[initials] = name
                    continue  # don't add to turns

            # It's a real dialogue turn
            key_section_done = True
            turns.append({
                "index":     len(turns),
                "speaker":   initials,
                "text":      rest,
                "timestamp": current_timestamp,
            })
            current_timestamp = None
            continue

        # Non-tab, non-timestamp text
        # Could be a header line like "Disc 1 of 1 - Main Interview" — skip if no turns yet
        if not turns:
            continue

        # Otherwise it's continuation text — append to last turn
        turns[-1]["text"] += " " + text.strip()

    # If speaker names weren't found in key lines, try extracting from intro speech
    # (fallback for Axon files where name is said in first turn)
    if not speakers:
        RE_NAME = re.compile(
            r'\b((?:Constable|Detective|Sergeant|Senior)\s+)?'
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+[A-Z]{2,}(?:\s+[A-Z]{2,})*)\b'
        )
        for turn in turns[:20]:
            for m in RE_NAME.finditer(turn["text"]):
                name = m.group(0).strip()
                if len(name) > 4 and turn["speaker"] not in speakers:
                    speakers[turn["speaker"]] = name

    unique_speakers = sorted(set(t["speaker"] for t in turns))

    return {
        "file_id":    file_id,
        "speakers":   speakers,
        "turns":      turns,
        "timestamps": timestamps,
        "stats": {
            "total_turns":       len(turns),
            "unique_speakers":   len(unique_speakers),
            "speaker_initials":  unique_speakers,
            "inline_timestamps": len(timestamps),
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Parse NZ Police interview .docx files")
    parser.add_argument("--docx_dir",   default="data/docx",   help="Folder of .docx files")
    parser.add_argument("--output_dir", default="data/parsed", help="Folder to write JSON files")
    args = parser.parse_args()

    docx_dir   = Path(args.docx_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    docx_files = sorted(docx_dir.glob("*.docx"))
    if not docx_files:
        print(f"[ERROR] No .docx files found in {docx_dir}")
        sys.exit(1)

    print(f"Parsing {len(docx_files)} .docx file(s)...\n")

    ok, errors = 0, []
    for i, path in enumerate(docx_files, 1):
        try:
            result = parse_file(path)
            s = result["stats"]

            out_path = output_dir / f"{path.stem}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            # Warn if speaker names weren't resolved
            name_warning = ""
            if len(result["speakers"]) < s["unique_speakers"]:
                missing = [sp for sp in s["speaker_initials"] if sp not in result["speakers"]]
                name_warning = f"  [WARN: no name for {missing}]"

            print(
                f"[{i:02d}/{len(docx_files)}] {path.name:<30} "
                f"turns={s['total_turns']:3d}  "
                f"speakers={s['speaker_initials']}  "
                f"names={list(result['speakers'].values())}"
                f"{name_warning}"
            )
            ok += 1
        except Exception as e:
            import traceback
            print(f"[{i:02d}/{len(docx_files)}] {path.name:<30} ERROR: {e}")
            traceback.print_exc()
            errors.append((path.name, str(e)))

    print(f"\n{'='*55}")
    print(f"Done. {ok}/{len(docx_files)} parsed successfully.")
    if errors:
        print("\nFailed files:")
        for name, err in errors:
            print(f"  {name}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()