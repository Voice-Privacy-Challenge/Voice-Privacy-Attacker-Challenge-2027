#!/usr/bin/env python3
"""Validate dev/test score coverage and package scores with recomputed EERs."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_multimodal_eer import eer_percent
from scripts.selected_systems import selection


def safe_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Use letters, digits, underscores, hyphens or dots; start with a letter or digit")
    return value


def read_trials(path):
    labels = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if len(fields) != 3 or fields[2] not in ("target", "nontarget"):
                raise ValueError(f"{path}:{number}: invalid trial row")
            key = tuple(fields[:2])
            if key in labels:
                raise ValueError(f"{path}:{number}: duplicate trial pair {key}")
            labels[key] = fields[2] == "target"
    if not labels or len(set(labels.values())) != 2:
        raise ValueError(f"{path}: both target and non-target pairs are required")
    return labels


def validate_scores(path, labels):
    scores = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"{path}:{number}: expected enrollment_id trial_id score (no header)")
            key = tuple(fields[:2])
            if key in scores:
                raise ValueError(f"{path}:{number}: duplicate score pair {key}")
            value = float(fields[2])
            if not math.isfinite(value):
                raise ValueError(f"{path}:{number}: non-finite score")
            scores[key] = value
    missing = labels.keys() - scores.keys()
    extra = scores.keys() - labels.keys()
    if missing or extra:
        raise ValueError(f"{path}: {len(missing)} missing and {len(extra)} extra trial pairs")
    positive = np.array([scores[k] for k in labels if labels[k]])
    negative = np.array([scores[k] for k in labels if not labels[k]])
    return eer_percent(positive, negative)


def add_bytes(archive, name, value):
    info = tarfile.TarInfo(name)
    info.size = len(value)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True, type=safe_name)
    parser.add_argument("--attacker", required=True, type=safe_name)
    parser.add_argument("--track", choices=("1", "2", "both"), default="both")
    parser.add_argument("--system", help="selection override, e.g. T24, track1_T3 or all")
    parser.add_argument("--text", choices=("asr_anon", "ref"), default="asr_anon")
    parser.add_argument("--scores-dir", type=Path, default=ROOT / "results/submission_scores")
    parser.add_argument("--branches", nargs="+", type=safe_name,
                        default=["acoustic", "content", "multimodal_balanced"],
                        help="include final attacker and all separable branches; defaults to the multimodal baseline")
    parser.add_argument("--output", type=Path, help="new .tar.gz path; existing files are never overwritten")
    args = parser.parse_args()
    if len(set(args.branches)) != len(args.branches):
        parser.error("--branches must not contain duplicates")
    selected = selection(args.system)
    systems = json.loads((ROOT / "configs/systems.json").read_text())
    chosen = [(str(i), group) for i, group in enumerate(selected, 1)
              if group and args.track in (str(i), "both")]
    if not chosen:
        parser.error("selection contains no systems for the requested track")
    prefix = f"{args.team}_{args.attacker}_{args.text}"
    output = args.output or ROOT / "results/submissions" / f"{prefix}.tar.gz"
    if output.exists():
        parser.error(f"output already exists: {output}; choose another --output")
    files = []
    summaries = {}
    scope = {}
    for track, group in chosen:
        track_name = f"track{track}"
        scope[track_name] = {
            "systems": [system["id"] for system in group],
            "covers_all_target_systems": {s["id"] for s in group} == {s["id"] for s in systems[track_name]},
        }
        summaries[track_name] = []
        for system in group:
            for lang in (("en",) if track == "1" else ("en", "de", "es", "fr")):
                for protocol in (("full",) if track == "1" else ("full", "cross_recording")):
                    for split in ("dev", "test"):
                        dataset = f"{'libri' if track == '1' else lang}_{split}"
                        trial_dir = f"{dataset}_trials_mixed"
                        if protocol == "cross_recording":
                            trial_dir += f"_{system['suffix']}"
                        trial_path = ROOT / "data" / trial_dir / ("trials" if protocol == "full" else "trials_cross")
                        labels = read_trials(trial_path)
                        for branch in args.branches:
                            relative = Path(track_name) / system["id"] / lang / protocol / split / f"{branch}.scores"
                            source = args.scores_dir / args.text / relative
                            if not source.is_file():
                                raise FileNotFoundError(f"Missing {source}. Run the Full and (for Track 2) cross-recording summaries first.")
                            eer = validate_scores(source, labels)
                            files.append((source, relative))
                            summaries[track_name].append([
                                track, system["id"], lang, protocol, split, branch,
                                f"{eer:.2f}", len(labels), sum(labels.values()),
                            ])
        print(f"validated {track_name}: {len(summaries[track_name])} score files", flush=True)
    # Validate every selected condition before creating the submission archive.
    manifest = {
        "team": args.team, "attacker": args.attacker, "text": args.text,
        "condition": "main" if args.text == "asr_anon" else "optional_reference_text",
        "branches": args.branches, "scope": scope, "eer_unit": "percent",
        "score_format": "enrollment_speaker_id trial_utterance_id score; no header; higher means same speaker",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            add_bytes(archive, f"{prefix}/manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
            for track_name, rows in summaries.items():
                stream = io.StringIO(newline="")
                writer = csv.writer(stream)
                writer.writerow(["track", "id", "lang", "protocol", "split", "branch", "eer", "n_pairs", "n_targets"])
                writer.writerows(rows)
                add_bytes(archive, f"{prefix}/{track_name}/eer.csv", stream.getvalue().encode())
            for source, relative in files:
                archive.add(source, arcname=f"{prefix}/{relative.as_posix()}", recursive=False)
        temporary.chmod(0o644)
        # Publish without replacing an existing submission, including concurrent writers.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"wrote {output}: {len(files)} validated score files")


if __name__ == "__main__":
    main()
