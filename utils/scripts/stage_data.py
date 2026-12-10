#!/usr/bin/env python3
"""Copy anonymized data and semi-informed ASV checkpoints into this repo.

Sources are read from LOCAL_VPC. Destinations are real directories, not
links. Old score files and utterance embeddings are left behind so the
next evaluation writes its own outputs under exp/.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get("LOCAL_VPC", ROOT.parent / "Voice-Privacy-Challenge-2026"))
SYSTEMS = json.loads((ROOT / "configs" / "systems.json").read_text())
ASV_SSL_FILES = (
    "WavLM-Large.pt",
    "embedding_model.ckpt",
    "classifier.ckpt",
    "normalizer.ckpt",
    "CKPT.yaml",
    "brain.ckpt",
    "counter.ckpt",
    "dataloader-TRAIN.ckpt",
)


def log(message: str) -> None:
    print(message, flush=True)


def remove_link(path: Path) -> None:
    if path.is_symlink():
        path.unlink()


def copy_tree(src: Path, dest: Path) -> None:
    remove_link(dest)
    if dest.exists():
        log(f"keep  {dest.relative_to(ROOT)}")
        return
    real = src.resolve()
    if not real.is_dir():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"copy  {real} -> {dest.relative_to(ROOT)}")
    subprocess.check_call(["cp", "-a", str(real), str(dest)])


def copy_asv_ssl() -> Path:
    src = LOCAL / "exp" / "asv_ssl"
    dest = ROOT / "exp" / "asv_ssl"
    remove_link(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ASV_SSL_FILES:
        target = dest / name
        if target.exists():
            continue
        origin = src / name
        if not origin.is_file():
            raise FileNotFoundError(origin)
        log(f"copy  {origin.name} -> exp/asv_ssl/{name}")
        shutil.copy2(origin, target)
    wavlm = dest / "WavLM-Large.pt"
    if not wavlm.is_file():
        raise FileNotFoundError(wavlm)
    return wavlm


def used_checkpoint(src: Path) -> Path:
    note = src / "ckpt_used.txt"
    if note.is_file():
        for line in note.read_text().splitlines():
            if line.startswith("ckpt_dir="):
                ckpt = Path(line.split("=", 1)[1])
                if ckpt.is_dir():
                    return ckpt
    numbered = []
    for path in src.glob("CKPT+*"):
        if path.is_dir() and path.name[5:].isdigit():
            numbered.append((int(path.name[5:]), path))
    if not numbered:
        raise FileNotFoundError(f"no checkpoint in {src}")
    return max(numbered)[1]


def copy_asv(src: Path, dest: Path, wavlm: Path) -> None:
    remove_link(dest)
    marker = dest / "MODEL_ONLY"
    if marker.is_file() and any(dest.glob("CKPT+*/embedding_model.ckpt")):
        log(f"keep  {dest.relative_to(ROOT)}")
        return
    if not src.is_dir():
        raise FileNotFoundError(src)
    ckpt = used_checkpoint(src)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("train_log.txt", "label_encoder.txt", "hyperparams.yaml", "ckpt_used.txt"):
        origin = src / name
        if origin.is_file() and not (dest / name).exists():
            shutil.copy2(origin, dest / name)
    ckpt_dest = dest / ckpt.name
    ckpt_dest.mkdir(exist_ok=True)
    for origin in ckpt.iterdir():
        if not origin.is_file() or origin.name in {"optimizer.ckpt", "WavLM-Large.pt"}:
            continue
        target = ckpt_dest / origin.name
        if not target.exists():
            shutil.copy2(origin, target)
    link = ckpt_dest / "WavLM-Large.pt"
    if not link.exists():
        os.link(wavlm, link)
    marker.write_text(f"checkpoint={ckpt.name}\nno previous scores or embeddings\n")
    log(f"model {dest.relative_to(ROOT)} {ckpt.name}")


def data_dirs() -> list[tuple[Path, Path]]:
    pairs = []
    for name in (
        "libri_dev_enrolls", "libri_dev_trials_mixed",
        "libri_test_enrolls", "libri_test_trials_mixed",
    ):
        pairs.append((LOCAL / "data" / name, ROOT / "data" / name))
    for lang in ("en", "de", "es", "fr"):
        for split in ("dev", "test"):
            for kind in ("enrolls", "trials_mixed"):
                name = f"{lang}_{split}_{kind}"
                pairs.append((LOCAL / "data" / name, ROOT / "data" / name))
    for system in SYSTEMS["track1"]:
        suffix = system["suffix"]
        for name in (
            "libri_dev_enrolls", "libri_dev_trials_mixed",
            "libri_test_enrolls", "libri_test_trials_mixed",
            "train-clean-360",
        ):
            folder = f"{name}_{suffix}"
            pairs.append((LOCAL / "data" / folder, ROOT / "data" / folder))
    train = SYSTEMS["track2_train"]
    for lang in SYSTEMS["track2_epochs"]:
        for system in SYSTEMS["track2"]:
            suffix = system["suffix"]
            for split in ("dev", "test"):
                for kind in ("enrolls", "trials_mixed"):
                    folder = f"{lang}_{split}_{kind}_{suffix}"
                    pairs.append((LOCAL / "data" / folder, ROOT / "data" / folder))
            folder = f"train_{train[lang]}_{suffix}"
            pairs.append((LOCAL / "data" / folder, ROOT / "data" / folder))
    return pairs


def asv_dirs() -> list[tuple[Path, Path]]:
    pairs = []
    for system in SYSTEMS["track1"]:
        name = f"asv_anon_{system['suffix']}"
        pairs.append((LOCAL / "exp" / name, ROOT / "exp" / name))
    for lang, epoch in SYSTEMS["track2_epochs"].items():
        for system in SYSTEMS["track2"]:
            name = f"asv_anon_track2_{epoch}_{lang}_{system['suffix']}"
            pairs.append((LOCAL / "exp" / name, ROOT / "exp" / name))
    return pairs


def main() -> None:
    if not LOCAL.is_dir():
        raise SystemExit(f"LOCAL_VPC does not exist: {LOCAL}")
    log(f"source {LOCAL}")
    for src, dest in data_dirs():
        copy_tree(src, dest)
    wavlm = copy_asv_ssl()
    for src, dest in asv_dirs():
        copy_asv(src, dest, wavlm)
    log("staging finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED {exc}", file=sys.stderr)
        raise
