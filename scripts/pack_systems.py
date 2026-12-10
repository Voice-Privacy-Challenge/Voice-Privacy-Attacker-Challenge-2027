#!/usr/bin/env python3
"""Pack one tar.gz per anonymization system from the original VPC tree.

Data directories use the team id. exp follows the published baseline layout:
anon-anon EER, scores, and results csv, plus result_for_rank. The semi-ASV
checkpoint recorded in ckpt_used.txt is included; other epochs are not.
ASR transcripts of the original trials go in common.tar.gz. Each system
archive also gets that system's anonymized-trial transcripts and WER table.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VPC = Path(os.environ.get("LOCAL_VPC", ROOT.parent / "Voice-Privacy-Challenge-2026"))
PACK = Path(os.environ.get("PACK_DIR", ROOT.parent / "attacker-packs"))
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


class Archive:
    def __init__(self, name: str):
        PACK.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.dest = PACK / f"{name}.tar.gz"
        self.done = PACK / f"{name}.done"
        self.partial = PACK / f"{name}.tar.partial"
        self.created = False

    def keep(self) -> bool:
        if self.done.is_file() and self.dest.is_file():
            log(f"keep  {self.dest}")
            return True
        if self.partial.exists():
            self.partial.unlink()
        if self.dest.exists():
            self.dest.unlink()
        return False

    def add(self, cwd: Path, arc_prefix: str, items: list[str], exclude: str | None = None) -> None:
        mode = "-cf" if not self.created and not self.partial.exists() else "-rf"
        cmd = ["tar", mode, str(self.partial), "-C", str(cwd), f"--transform=s,^\\./,{arc_prefix}/,"]
        if exclude:
            cmd.append(f"--exclude={exclude}")
        cmd.extend(items)
        subprocess.check_call(cmd)
        self.created = True

    def add_exact(self, cwd: Path, relative: str) -> None:
        mode = "-cf" if not self.created and not self.partial.exists() else "-rf"
        subprocess.check_call(["tar", mode, str(self.partial), "-C", str(cwd), relative])
        self.created = True

    def finish(self) -> None:
        with self.dest.open("wb") as out:
            subprocess.check_call(["pigz", "-p", "16", "-c", str(self.partial)], stdout=out)
        self.partial.unlink()
        self.done.write_text("ok\n")
        log(f"done  {self.dest.name} {self.dest.stat().st_size / 1024**3:.1f}G")


def add_asr_dir(archive: Archive, source: Path, arcname: str) -> None:
    """Pack one ASR result directory: the transcript and the per-utterance WER.

    The recognition model is not packed. ``arcname`` is the path inside the
    archive, with the team id in place of the source suffix.
    """
    text = source / "text"
    if not text.is_file():
        raise FileNotFoundError(text)
    log(f"  asr  {arcname}")
    tmp = Path(tempfile.mkdtemp())
    try:
        dest = tmp / arcname
        dest.mkdir(parents=True)
        shutil.copy2(text, dest / "text")
        wer = source / "wer"
        if wer.is_file():
            shutil.copy2(wer, dest / "wer")
        archive.add_exact(tmp, arcname)
    finally:
        shutil.rmtree(tmp)


def add_asr_csv(archive: Archive, source: Path, arcname: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    log(f"  asr  {arcname}")
    tmp = Path(tempfile.mkdtemp())
    try:
        dest = tmp / arcname
        dest.parent.mkdir(parents=True)
        shutil.copy2(source, dest)
        archive.add_exact(tmp, arcname)
    finally:
        shutil.rmtree(tmp)


def add_kaldi(archive: Archive, source: Path, arcname: str, old_suffix: str, new_suffix: str) -> None:
    real = source.resolve()
    if not real.is_dir():
        raise FileNotFoundError(source)
    log(f"  data {arcname}")
    archive.add(real, arcname, ["."], exclude="wav.scp")
    wav = real / "wav.scp"
    if not wav.is_file():
        return
    text = wav.read_text(encoding="utf-8", errors="replace")
    text = text.replace(f"_{old_suffix}/", f"_{new_suffix}/")
    text = text.replace(f"_{old_suffix}\n", f"_{new_suffix}\n")
    tmp = Path(tempfile.mkdtemp())
    try:
        target = tmp / arcname / "wav.scp"
        target.parent.mkdir(parents=True)
        target.write_text(text)
        archive.add_exact(tmp, f"{arcname}/wav.scp")
    finally:
        shutil.rmtree(tmp)


def scoring_checkpoint(source: Path) -> Path:
    """Return the checkpoint directory that produced the published scores.

    ckpt_used.txt is written by the evaluation that created those scores.
    The directory must be CKPT+<epoch> so scan_checkpoint can select it when
    it is the only checkpoint in the packed model directory.
    """
    marker = source / "ckpt_used.txt"
    if not marker.is_file():
        raise FileNotFoundError(f"no ckpt_used.txt in {source}")
    recorded = None
    for line in marker.read_text(encoding="utf-8").splitlines():
        if line.startswith("ckpt_dir="):
            recorded = Path(line.split("=", 1)[1].strip())
            break
    if recorded is None:
        raise FileNotFoundError(f"ckpt_dir missing in {marker}")
    ckpt = recorded if recorded.is_dir() else source / recorded.name
    if not re.fullmatch(r"CKPT\+\d+", ckpt.name):
        raise ValueError(f"scoring checkpoint must be named CKPT+<epoch>, got {ckpt.name}")
    if not ckpt.is_dir():
        raise FileNotFoundError(ckpt)
    for required in ("embedding_model.ckpt", "WavLM-Large.pt"):
        if not (ckpt / required).is_file():
            raise FileNotFoundError(ckpt / required)
    return ckpt


def add_published_exp(archive: Archive, pairs: list[tuple[Path, str]], summary_track: str, old: str, new: str) -> None:
    """Pack EER, scores, results, and the semi-ASV checkpoint used for those scores."""
    tmp = Path(tempfile.mkdtemp())
    try:
        for source, arcname in pairs:
            if not source.is_dir():
                raise FileNotFoundError(source)
            base = tmp / arcname
            base.mkdir(parents=True)
            copied = 0
            for child in sorted(source.iterdir()):
                anon_anon = child.is_dir() and f"_{old}-" in child.name and child.name.endswith(f"_{old}")
                if not anon_anon:
                    continue
                dest_name = child.name.replace(f"_{old}", f"_{new}")
                shutil.copytree(child, base / dest_name, symlinks=True)
                copied += 1
                log(f"  score {arcname}/{dest_name}")
            if copied == 0:
                raise FileNotFoundError(f"no anon-anon scores in {source}")
            csv_name = f"results_{old}.csv"
            csv = source / csv_name
            if not csv.is_file():
                raise FileNotFoundError(csv)
            shutil.copy2(csv, base / f"results_{new}.csv")
            ckpt = scoring_checkpoint(source)
            shutil.copytree(
                ckpt,
                base / ckpt.name,
                symlinks=True,
                ignore=lambda _directory, names: [name for name in names if name == "optimizer.ckpt"],
            )
            (base / "ckpt_used.txt").write_text(
                f"ckpt_dir={ckpt.name}\nembedding_model.ckpt={ckpt.name}/embedding_model.ckpt\n",
                encoding="utf-8",
            )
            log(f"  ckpt  {arcname}/{ckpt.name}")
        summary = tmp / "exp" / "results_summary" / summary_track
        summary.mkdir(parents=True)
        rank = VPC / "exp" / "results_summary" / summary_track / f"result_for_rank_{old}"
        if rank.is_file():
            shutil.copy2(rank, summary / f"result_for_rank_{new}")
            shutil.copy2(rank, tmp / "exp" / f"result_for_rank_{new}")
            log(f"  rank  exp/result_for_rank_{new}")
        submission = VPC / "exp" / "results_summary" / summary_track / f"result_for_submission_{old}.zip"
        if submission.is_file():
            shutil.copy2(submission, summary / f"result_for_submission_{new}.zip")
            log(f"  rank  exp/results_summary/{summary_track}/result_for_submission_{new}.zip")
        archive.add_exact(tmp, "exp")
    finally:
        shutil.rmtree(tmp)


def require_enroll_asr(path: Path) -> None:
    if not (path / "text").is_file():
        raise FileNotFoundError(
            f"missing enrollment ASR {path / 'text'}. Run scripts/transcribe_missing_asr.py first."
        )


def pack_track1(system: dict) -> None:
    new = system["suffix"]
    old = system["source_suffix"]
    archive = Archive(f"track1_{system['id']}")
    if archive.keep():
        return
    for split in ("dev", "test"):
        require_enroll_asr(ROOT / "exp" / "asr" / f"libri_{split}_enrolls_asr_{new}")
    log(f"pack  {archive.dest.name}")
    for split in ("dev", "test"):
        for kind in ("enrolls", "trials_mixed"):
            folder = f"libri_{split}_{kind}_{old}"
            add_kaldi(archive, VPC / "data" / folder, f"data/libri_{split}_{kind}_{new}", old, new)
    add_kaldi(archive, VPC / "data" / f"train-clean-360_{old}", f"data/train-clean-360_{new}", old, new)
    add_published_exp(
        archive,
        [(VPC / "exp" / f"asv_anon_{old}", f"exp/asv_anon_{new}")],
        "track1",
        old,
        new,
    )
    asr = VPC / "exp" / "asr"
    for split in ("dev", "test"):
        add_asr_dir(archive, asr / f"libri_{split}_asr_{old}", f"exp/asr/libri_{split}_asr_{new}")
    add_asr_csv(archive, asr / f"results_{old}.csv", f"exp/asr/results_{new}.csv")
    for split in ("dev", "test"):
        enroll_asr = ROOT / "exp" / "asr" / f"libri_{split}_enrolls_asr_{new}"
        add_asr_dir(archive, enroll_asr, f"exp/asr/libri_{split}_enrolls_asr_{new}")
    archive.finish()


def pack_track2(system: dict) -> None:
    new = system["suffix"]
    old = system["source_suffix"]
    archive = Archive(f"track2_{system['id']}")
    if archive.keep():
        return
    for lang in SYSTEMS["track2_epochs"]:
        for split in ("dev", "test"):
            require_enroll_asr(ROOT / "exp" / "openai" / "whisper-large-v3" / f"{lang}_{split}_enrolls_asr_{new}")
    log(f"pack  {archive.dest.name}")
    train = SYSTEMS["track2_train"]
    for lang, epoch in SYSTEMS["track2_epochs"].items():
        for split in ("dev", "test"):
            for kind in ("enrolls", "trials_mixed"):
                folder = f"{lang}_{split}_{kind}_{old}"
                add_kaldi(archive, VPC / "data" / folder, f"data/{lang}_{split}_{kind}_{new}", old, new)
        add_kaldi(
            archive,
            VPC / "data" / f"train_{train[lang]}_{old}",
            f"data/train_{train[lang]}_{new}",
            old,
            new,
        )
    pairs = [
        (
            VPC / "exp" / f"asv_anon_track2_{epoch}_{lang}_{old}",
            f"exp/asv_anon_track2_{epoch}_{lang}_{new}",
        )
        for lang, epoch in SYSTEMS["track2_epochs"].items()
    ]
    add_published_exp(archive, pairs, "track2", old, new)
    whisper = VPC / "exp" / "openai" / "whisper-large-v3"
    for lang in SYSTEMS["track2_epochs"]:
        for split in ("dev", "test"):
            add_asr_dir(
                archive,
                whisper / f"{lang}_{split}_asr_{old}",
                f"exp/openai/whisper-large-v3/{lang}_{split}_asr_{new}",
            )
    add_asr_csv(
        archive,
        whisper / f"results_{old}.csv",
        f"exp/openai/whisper-large-v3/results_{new}.csv",
    )
    for lang in SYSTEMS["track2_epochs"]:
        for split in ("dev", "test"):
            enroll_asr = ROOT / "exp" / "openai" / "whisper-large-v3" / f"{lang}_{split}_enrolls_asr_{new}"
            add_asr_dir(archive, enroll_asr, f"exp/openai/whisper-large-v3/{lang}_{split}_enrolls_asr_{new}")
    archive.finish()


def pack_common() -> None:
    archive = Archive("common")
    if archive.keep():
        return
    log(f"pack  {archive.dest.name}")
    names = [
        "libri_dev_enrolls", "libri_dev_trials_mixed",
        "libri_test_enrolls", "libri_test_trials_mixed",
    ]
    for lang in ("en", "de", "es", "fr"):
        for split in ("dev", "test"):
            names.append(f"{lang}_{split}_enrolls")
            names.append(f"{lang}_{split}_trials_mixed")
    for name in names:
        add_kaldi(archive, VPC / "data" / name, f"data/{name}", name, name)
    ssl = VPC / "exp" / "asv_ssl"
    tmp = Path(tempfile.mkdtemp())
    try:
        base = tmp / "exp" / "asv_ssl"
        base.mkdir(parents=True)
        for name in ASV_SSL_FILES:
            origin = ssl / name
            if not origin.is_file():
                raise FileNotFoundError(origin)
            shutil.copy2(origin, base / name)
        archive.add_exact(tmp, "exp/asv_ssl")
    finally:
        shutil.rmtree(tmp)
    heads = ROOT / "exp" / "att_text"
    if not heads.is_dir():
        raise FileNotFoundError(heads)
    archive.add_exact(ROOT, "exp/att_text")
    segments = Path(tempfile.mkdtemp())
    try:
        for lang in ("en", "de", "es", "fr"):
            for split in ("dev", "test"):
                origin = VPC / "corpora" / lang / split / "segments.txt"
                if not origin.is_file():
                    raise FileNotFoundError(origin)
                dest = segments / "corpora" / lang / split
                dest.mkdir(parents=True)
                shutil.copy2(origin, dest / "segments.txt")
        archive.add_exact(segments, "corpora")
    finally:
        shutil.rmtree(segments)
    asr = VPC / "exp" / "asr"
    for split in ("dev", "test"):
        add_asr_dir(archive, asr / f"libri_{split}_asr", f"exp/asr/libri_{split}_asr")
    whisper = VPC / "exp" / "openai" / "whisper-large-v3"
    for lang in ("en", "de", "es", "fr"):
        for split in ("dev", "test"):
            add_asr_dir(
                archive,
                whisper / f"{lang}_{split}_asr",
                f"exp/openai/whisper-large-v3/{lang}_{split}_asr",
            )
    archive.finish()


def main() -> None:
    import argparse
    sys.path.insert(0, str(ROOT / "scripts"))
    from selected_systems import selection

    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default=None, help="overrides configs/systems.json select")
    args = parser.parse_args()
    if not VPC.is_dir():
        raise SystemExit(f"LOCAL_VPC does not exist: {VPC}")
    track1, track2 = selection(args.system)
    log(f"source {VPC}")
    log(f"output {PACK}")
    pack_common()
    log("select " + ", ".join(s["id"] for s in track1 + track2))
    for system in track1:
        pack_track1(system)
    for system in track2:
        pack_track2(system)
    log("packing finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED {exc}", file=sys.stderr)
        raise
