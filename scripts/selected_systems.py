#!/usr/bin/env python3
"""Resolve configs/systems.json "select" into the systems to pack, download, and score.

"all" keeps every system. A team id such as T24 or BM3 keeps that id on every
track where it exists. track1_T24 or track2_BM3 keeps one archive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = json.loads((ROOT / "configs" / "systems.json").read_text())


def selection(override: str | None = None):
    raw = (override if override is not None else SYSTEMS.get("select", "all"))
    raw = (raw or "all").strip()
    if raw.lower() == "all":
        return list(SYSTEMS["track1"]), list(SYSTEMS["track2"])
    if raw.startswith("track1_"):
        team = raw[len("track1_"):]
        chosen = [s for s in SYSTEMS["track1"] if team in (s["id"], s["suffix"])]
        if not chosen:
            raise SystemExit(f"unknown system: {raw}")
        return chosen, []
    if raw.startswith("track2_"):
        team = raw[len("track2_"):]
        chosen = [s for s in SYSTEMS["track2"] if team in (s["id"], s["suffix"])]
        if not chosen:
            raise SystemExit(f"unknown system: {raw}")
        return [], chosen
    track1 = [s for s in SYSTEMS["track1"] if raw in (s["id"], s["suffix"])]
    track2 = [s for s in SYSTEMS["track2"] if raw in (s["id"], s["suffix"])]
    if not track1 and not track2:
        raise SystemExit(f"unknown system: {raw}. Use all, a team id such as T24, or track1_T24.")
    return track1, track2


def archives(override: str | None = None):
    track1, track2 = selection(override)
    return [f"track1_{s['id']}" for s in track1] + [f"track2_{s['id']}" for s in track2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default=None, help="overrides configs/systems.json select")
    parser.add_argument("--track", choices=("1", "2"), help="print team ids for one track")
    parser.add_argument("--match", metavar="ARCHIVE", help="exit 0 when this archive is selected")
    args = parser.parse_args()
    if args.match:
        raise SystemExit(0 if args.match in archives(args.system) else 1)
    track1, track2 = selection(args.system)
    chosen = track1 if args.track == "1" else track2 if args.track == "2" else None
    if chosen is None:
        for name in archives(args.system):
            print(name)
        return
    for system in chosen:
        print(system["id"])


if __name__ == "__main__":
    main()
