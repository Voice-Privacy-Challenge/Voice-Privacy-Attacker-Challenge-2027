#!/usr/bin/env python3
"""Track 2 cross-recording EER from saved utterance embeddings.

Reads data/<lang>_<split>_trials_mixed_<system>/trials_cross. Enrollment
profiles are the mean of the utterances assigned to enrollment by source
recording, not the original enrollment directory. Acoustic and content
scores on that list are new. Multimodal fusion is the class-balanced
logistic regression fit on the official Full development trials, applied
unchanged to the cross-recording evaluation trials.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import run_multimodal_eer as full

ROOT = full.ROOT
SYSTEMS = full.SYSTEMS
VPC = Path(os.environ.get("LOCAL_VPC", ROOT.parent / "Voice-Privacy-Challenge-2026"))
_local_corpora = ROOT / "corpora"
if os.environ.get("MLS_CORPORA"):
    CORPORA = Path(os.environ["MLS_CORPORA"])
elif (_local_corpora / "en" / "dev" / "segments.txt").is_file():
    CORPORA = _local_corpora
else:
    CORPORA = VPC / "corpora"

# ASR-text benchmark for Table 3 cross-recording. Multimodal uses the balanced Full-dev fit.
EXPECTED = {
    ('BM3', 'en'): (27.88, 30.87, 27.23),
    ('T3', 'en'): (22.41, 30.61, 22.30),
    ('T7', 'en'): (30.82, 31.06, 27.41),
    ('T24', 'en'): (45.72, 30.26, 29.90),
    ('BM3', 'de'): (49.41, 40.44, 40.11),
    ('T3', 'de'): (38.85, 39.04, 37.07),
    ('T7', 'de'): (42.23, 40.04, 38.52),
    ('T24', 'de'): (43.34, 40.11, 39.52),
    ('BM3', 'es'): (46.56, 38.76, 38.72),
    ('T3', 'es'): (33.90, 37.86, 31.90),
    ('T7', 'es'): (44.54, 38.75, 37.19),
    ('T24', 'es'): (45.65, 37.73, 37.16),
    ('BM3', 'fr'): (47.21, 33.28, 33.26),
    ('T3', 'fr'): (35.72, 33.08, 28.88),
    ('T7', 'fr'): (39.14, 32.24, 28.37),
    ('T24', 'fr'): (44.81, 32.81, 32.17),
}


# Benchmark for the explicitly selected reference-text condition.
EXPECTED_REF = {
    ("BM3", "en"): (27.88, 30.52, 27.17),
    ("T3", "en"): (22.41, 30.52, 22.29),
    ("T7", "en"): (30.82, 30.52, 27.42),
    ("T24", "en"): (45.72, 30.52, 30.26),
    ("BM3", "de"): (49.41, 38.92, 39.45),
    ("T3", "de"): (38.85, 38.92, 36.74),
    ("T7", "de"): (42.23, 38.92, 37.86),
    ("T24", "de"): (43.34, 38.92, 38.72),
    ("BM3", "es"): (46.56, 38.27, 37.59),
    ("T3", "es"): (33.90, 38.27, 30.37),
    ("T7", "es"): (44.54, 38.27, 36.45),
    ("T24", "es"): (45.65, 38.27, 37.13),
    ("BM3", "fr"): (47.21, 31.08, 31.08),
    ("T3", "fr"): (35.72, 31.08, 27.92),
    ("T7", "fr"): (39.14, 31.08, 27.01),
    ("T24", "fr"): (44.81, 31.08, 30.51),
}

def read_utt2spk(path: Path) -> dict[str, str]:
    mapping = {}
    for line in path.open():
        utterance, speaker = line.split()[:2]
        mapping[utterance] = speaker
    return mapping


def read_recordings(path: Path) -> dict[str, str]:
    utt2url = {}
    for line in path.open():
        utterance, url = line.rstrip("\n").split("\t")[:2]
        utt2url[utterance] = url
    return utt2url


def assign(enroll: dict[str, str], trial: dict[str, str], utt2url: dict[str, str]):
    """Whole recordings to enrollment, smallest first, one recording left for test."""
    recordings = defaultdict(lambda: defaultdict(list))
    for utterance, speaker in {**trial, **enroll}.items():
        url = utt2url.get(utterance)
        if url is None:
            raise KeyError(f"{utterance} is missing from segments.txt")
        recordings[speaker][url].append(utterance)
    original_count = defaultdict(int)
    for speaker in enroll.values():
        original_count[speaker] += 1
    enrollment = {}
    test = {}
    for speaker, urls in recordings.items():
        if len(urls) < 2:
            continue
        items = sorted(
            ((len(utts), url, utts) for url, utts in urls.items()),
            key=lambda item: (item[0], item[1]),
        )
        taken = []
        index = 0
        while index < len(items) - 1 and len(taken) < original_count[speaker]:
            taken.extend(items[index][2])
            index += 1
        held = [utterance for item in items[index:] for utterance in item[2]]
        if taken and held:
            enrollment[speaker] = taken
            test[speaker] = held
    return enrollment, test


def protocol(lang: str, split: str):
    enroll = read_utt2spk(ROOT / "data" / f"{lang}_{split}_enrolls" / "utt2spk")
    trial = read_utt2spk(ROOT / "data" / f"{lang}_{split}_trials_mixed" / "utt2spk")
    segments = CORPORA / lang / split / "segments.txt"
    if not segments.is_file():
        raise FileNotFoundError(segments)
    return assign(enroll, trial, read_recordings(segments))


def load_cross_trials(path: Path) -> dict[tuple[str, str], int]:
    if not path.is_file():
        raise FileNotFoundError(path)
    labels = {}
    for line in path.open():
        enroll, trial, label = line.split()[:3]
        labels[(enroll, trial)] = 1 if label == "target" else 0
    return labels


def check_trials(enrollment, test, labels: dict[tuple[str, str], int]) -> None:
    expected = {}
    for speaker, utterances in test.items():
        for utterance in utterances:
            for enroll_speaker in enrollment:
                expected[(enroll_speaker, utterance)] = 1 if enroll_speaker == speaker else 0
    if expected != labels:
        raise SystemExit(
            f"trials_cross does not match the recording assignment "
            f"({len(labels)} lines in file, {len(expected)} from segments.txt)"
        )


def pool_embeddings(directories: list[Path]) -> dict[str, np.ndarray]:
    pool = {}
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        pool.update(full.load_pool(directory))
    return pool


def cosine_scores(pool, enrollment, labels):
    speakers = sorted({enroll for enroll, _ in labels})
    utterances = sorted({trial for _, trial in labels})
    means = []
    for speaker in speakers:
        vectors = enrollment.get(speaker)
        if not vectors:
            raise KeyError(f"speaker {speaker} has no enrollment utterances")
        missing = [utterance for utterance in vectors if utterance not in pool]
        if missing:
            raise KeyError(f"speaker {speaker} missing {len(missing)} enrollment embeddings")
        means.append(np.mean([pool[utterance] for utterance in vectors], axis=0))
    missing_utts = [utterance for utterance in utterances if utterance not in pool]
    if missing_utts:
        raise KeyError(f"missing {len(missing_utts)} trial embeddings")
    enroll = np.stack(means)
    test = np.stack([pool[utterance] for utterance in utterances])
    enroll = enroll / np.linalg.norm(enroll, axis=1, keepdims=True)
    test = test / np.linalg.norm(test, axis=1, keepdims=True)
    similarity = enroll @ test.T
    speaker_index = {speaker: index for index, speaker in enumerate(speakers)}
    utterance_index = {utterance: index for index, utterance in enumerate(utterances)}
    return {
        pair: float(similarity[speaker_index[pair[0]], utterance_index[pair[1]]])
        for pair in labels
    }


def text_pool(lang: str, split: str, suffix: str | None = None):
    base = ROOT / "exp" / "att_text" / "results" / "track2" / "cosine_out" / "emb_text"
    if suffix is None:
        names = (f"{lang}_{split}_enrolls", f"{lang}_{split}_trials_mixed")
    else:
        names = (f"{lang}_{split}_enrolls_asr_{suffix}", f"{lang}_{split}_asr_{suffix}")
    return pool_embeddings([base / name for name in names])


def acoustic_pool(model_dir: Path, lang: str, split: str, suffix: str):
    base = model_dir / "cosine_out" / "emb_xvect"
    return pool_embeddings([
        base / f"{lang}_{split}_enrolls_{suffix}",
        base / f"{lang}_{split}_trials_mixed_{suffix}",
    ])


def fit_balanced(dev):
    scaler = StandardScaler()
    dev_norm = scaler.fit_transform(np.column_stack([dev[0], dev[1]]))
    classifier = LogisticRegression(C=1e12, solver="lbfgs", max_iter=500, class_weight="balanced")
    classifier.fit(dev_norm, dev[2])
    return scaler, classifier


def apply_fusion(scaler, classifier, acoustic, content, labels, return_scores=False):
    keys = [key for key in labels if key in acoustic and key in content]
    if len(keys) != len(labels):
        raise KeyError(f"missing paired scores: {len(labels) - len(keys)}")
    features = np.column_stack([
        np.array([acoustic[key] for key in keys]),
        np.array([content[key] for key in keys]),
    ])
    label = np.array([labels[key] for key in keys], dtype=np.int8)
    fused = classifier.decision_function(scaler.transform(features))
    eer = full.eer_percent(fused[label == 1], fused[label == 0])
    return (eer, fused) if return_scores else eer


def eer_of(scores, labels):
    values = np.array([scores[key] for key in labels])
    label = np.array([labels[key] for key in labels], dtype=np.int8)
    return full.eer_percent(values[label == 1], values[label == 0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default=None, help="team id, for example T24")
    parser.add_argument("--text", choices=("ref", "asr_anon"), default="asr_anon")
    parser.add_argument("--csv-dir", default="results/reproduced",
                        help="directory containing track2/ dev/test CSVs")
    parser.add_argument("--scores-dir", default="results/submission_scores",
                        help="directory for per-pair submission scores")
    args = parser.parse_args()
    if args.system:
        chosen = [s for s in SYSTEMS["track2"] if args.system in (s["id"], s["suffix"])]
        if not chosen:
            raise SystemExit(f"unknown track2 team id: {args.system}")
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from selected_systems import selection
        _, chosen = selection(None)
        if not chosen:
            print("select does not include a Track 2 system")
            return

    protocols = {(lang, split): protocol(lang, split) for lang in ("en", "de", "es", "fr") for split in ("dev", "test")}
    text_scores = {}
    for lang in ("en", "de", "es", "fr"):
        for split in ("dev", "test"):
            enrollment, test = protocols[(lang, split)]
            labels = load_cross_trials(ROOT / "data" / f"{lang}_{split}_trials_mixed" / "trials_cross")
            check_trials(enrollment, test, labels)
            if args.text == "ref":
                text_scores[(lang, split)] = cosine_scores(text_pool(lang, split), enrollment, labels)

    rows = ["track\tid\tlang\tacoustic\tcontent\tmultimodal_balanced\texpected_acoustic\texpected_content\texpected_multimodal"]
    dev_rows = []
    for lang in ("en", "de", "es", "fr"):
        for system in chosen:
            suffix = system["suffix"]
            epoch = SYSTEMS["track2_epochs"][lang]
            model = ROOT / "exp" / f"asv_anon_track2_{epoch}_{lang}_{suffix}"
            full_dev = full.split_arrays("2", system, lang, "dev", args.text)
            scaler, classifier = fit_balanced(full_dev)
            for split in ("dev", "test"):
                labels = load_cross_trials(ROOT / "data" / f"{lang}_{split}_trials_mixed_{suffix}" / "trials_cross")
                enrollment, held = protocols[(lang, split)]
                check_trials(enrollment, held, labels)
                try:
                    vectors = acoustic_pool(model, lang, split, suffix)
                except FileNotFoundError as exc:
                    raise SystemExit(
                        f"Missing acoustic embeddings for {system['id']} ({lang}, {split}): {exc}. "
                        f"Run ./02_run_evaluation_track2.sh {system['id']} without skipping stages first. "
                        "No summary was written."
                    ) from exc
                acoustic_scores = cosine_scores(vectors, enrollment, labels)
                if args.text == "asr_anon":
                    content_scores = cosine_scores(text_pool(lang, split, suffix), enrollment, labels)
                else:
                    content_scores = text_scores[(lang, split)]
                acoustic = eer_of(acoustic_scores, labels)
                content = eer_of(content_scores, labels)
                multimodal, fused = apply_fusion(
                    scaler, classifier, acoustic_scores, content_scores, labels, return_scores=True)
                full.write_submission_scores(
                    ROOT / args.scores_dir, "2", system["id"], lang, "cross_recording", split,
                    args.text, labels,
                    {"acoustic": [acoustic_scores[k] for k in labels],
                     "content": [content_scores[k] for k in labels],
                     "multimodal_balanced": fused})
                if split == "test":
                    expected = (EXPECTED_REF if args.text == "ref" else EXPECTED)[(system["id"], lang)]
                    row = (
                        f"2\t{system['id']}\t{lang}\t{acoustic:.2f}\t{content:.2f}\t{multimodal:.2f}\t"
                        f"{expected[0]:.2f}\t{expected[1]:.2f}\t{expected[2]:.2f}"
                    )
                    print(row, flush=True)
                    rows.append(row)
                else:
                    dev_rows.append(
                        f"2\t{system['id']}\t{lang}\t{acoustic:.2f}\t{content:.2f}\t{multimodal:.2f}\t\t\t"
                    )
    full.write_split_csv(ROOT / args.csv_dir, rows[0], rows[1:], dev_rows,
                         args.text, cross=True)


if __name__ == "__main__":
    main()
