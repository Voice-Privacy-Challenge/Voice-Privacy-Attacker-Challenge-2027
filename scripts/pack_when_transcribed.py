#!/usr/bin/env python3
"""Start scripts/pack_systems.py after the enrollment ASR transcripts are complete.

The transcription job can leave a text file in place before it has finished
that dataset. This waits until every enrollment transcript has one line per
enrollment utterance, and until transcribe_missing_asr.py has exited. A stop
before that point does not start packing.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VPC = Path(__import__("os").environ.get("LOCAL_VPC", ROOT.parent / "Voice-Privacy-Challenge-2026"))
SYSTEMS = json.loads((ROOT / "configs" / "systems.json").read_text())


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def scp_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def expected() -> list[tuple[Path, int]]:
    rows = []
    for system in SYSTEMS["track1"]:
        old, new = system["source_suffix"], system["suffix"]
        for split in ("dev", "test"):
            audio = VPC / "data" / f"libri_{split}_enrolls_{old}" / "wav.scp"
            text = ROOT / "exp" / "asr" / f"libri_{split}_enrolls_asr_{new}" / "text"
            rows.append((text, scp_count(audio)))
    for system in SYSTEMS["track2"]:
        old, new = system["source_suffix"], system["suffix"]
        for lang in SYSTEMS["track2_epochs"]:
            for split in ("dev", "test"):
                audio = VPC / "data" / f"{lang}_{split}_enrolls_{old}" / "wav.scp"
                text = ROOT / "exp" / "openai" / "whisper-large-v3" / f"{lang}_{split}_enrolls_asr_{new}" / "text"
                rows.append((text, scp_count(audio)))
    return rows


def transcribe_running() -> bool:
    result = subprocess.run(
        ["pgrep", "-f", "scripts/transcribe_missing_asr.py"],
        stdout=subprocess.DEVNULL,
    )
    return result.returncode == 0


def incomplete(rows: list[tuple[Path, int]]) -> list[tuple[Path, int, int]]:
    short = []
    for path, count in rows:
        got = line_count(path)
        if got != count:
            short.append((path, got, count))
    return short


def main() -> None:
    poll = 60
    if len(sys.argv) > 1:
        poll = int(sys.argv[1])
    rows = expected()
    log(f"waiting for {len(rows)} enrollment transcripts, then packing")
    while True:
        short = incomplete(rows)
        running = transcribe_running()
        if not short and not running:
            break
        if not running and short:
            shown = ", ".join(f"{path.parent.name} {got}/{count}" for path, got, count in short[:4])
            raise SystemExit(f"transcription stopped with {len(short)} files incomplete: {shown}")
        log(f"still transcribing, {len(short)} files incomplete")
        time.sleep(poll)
    log("transcripts complete, starting scripts/pack_systems.py")
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "pack_systems.py")], cwd=ROOT)
    log("packing finished")


if __name__ == "__main__":
    main()
