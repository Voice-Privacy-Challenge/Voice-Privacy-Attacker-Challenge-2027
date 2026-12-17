#!/usr/bin/env python3
"""Multimodal EER from acoustic and content scores on the official development trials.

Each score is z-normalized with the development-set mean and standard
deviation. Logistic regression is fit on the development labels and applied
unchanged to the evaluation trials.

The class-balanced fit (class_weight="balanced") is the baseline fusion and
gives the Multimodal columns of Tables 2 and 3 in the evaluation plan. The
unweighted fit is also reported, for comparison only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SYSTEMS = json.loads((ROOT / "configs" / "systems.json").read_text())

# ASR-text benchmark for Tables 2 and 3 (Full), using the class-balanced fit.
EXPECTED = {
    ('1', 'T3', ''): (43.43, 34.60, None, 34.20),
    ('1', 'T24', ''): (36.11, 34.83, None, 33.81),
    ('1', 'T7', ''): (31.08, 34.70, None, 30.99),
    ('1', 'B5', ''): (17.05, 34.80, None, 17.06),
    ('1', 'T1', ''): (17.35, 35.11, None, 17.25),
    ('1', 'T13', ''): (8.73, 34.60, None, 8.54),
    ('1', 'T23', ''): (19.46, 35.10, None, 19.25),
    ('2', 'BM3', 'en'): (20.40, 20.09, None, 16.50),
    ('2', 'BM3', 'de'): (46.05, 27.61, None, 27.47),
    ('2', 'BM3', 'es'): (45.92, 28.22, None, 28.06),
    ('2', 'BM3', 'fr'): (46.25, 27.75, None, 27.75),
    ('2', 'T3', 'en'): (17.67, 19.58, None, 13.59),
    ('2', 'T3', 'de'): (36.03, 26.87, None, 24.61),
    ('2', 'T3', 'es'): (34.95, 27.42, None, 24.54),
    ('2', 'T3', 'fr'): (35.93, 27.90, None, 25.41),
    ('2', 'T7', 'en'): (26.39, 19.62, None, 16.98),
    ('2', 'T7', 'de'): (37.61, 26.91, None, 25.20),
    ('2', 'T7', 'es'): (39.96, 26.88, None, 25.58),
    ('2', 'T7', 'fr'): (40.51, 27.31, None, 25.56),
    ('2', 'T24', 'en'): (44.81, 20.02, None, 19.89),
    ('2', 'T24', 'de'): (42.35, 26.46, None, 26.32),
    ('2', 'T24', 'es'): (43.87, 26.62, None, 25.82),
    ('2', 'T24', 'fr'): (44.55, 26.98, None, 26.44),
}


# Benchmark for the explicitly selected reference-text condition.
EXPECTED_REF = {
    ("1", "T3", ""): (43.43, 34.80, None, 34.10),
    ("1", "T24", ""): (36.11, 34.80, None, 33.90),
    ("1", "T7", ""): (31.08, 34.80, None, 31.29),
    ("1", "B5", ""): (17.05, 34.80, None, 17.05),
    ("1", "T1", ""): (17.35, 34.80, None, 17.25),
    ("1", "T13", ""): (8.73, 34.80, None, 8.63),
    ("1", "T23", ""): (19.46, 34.80, None, 19.15),
    ("2", "BM3", "en"): (20.39, 19.11, None, 15.88),
    ("2", "T3", "en"): (17.67, 19.11, None, 13.56),
    ("2", "T7", "en"): (26.39, 19.11, None, 16.72),
    ("2", "T24", "en"): (44.81, 19.11, None, 18.89),
    ("2", "BM3", "de"): (46.05, 25.58, None, 25.69),
    ("2", "T3", "de"): (36.03, 25.58, None, 23.67),
    ("2", "T7", "de"): (37.61, 25.58, None, 24.47),
    ("2", "T24", "de"): (42.35, 25.58, None, 25.13),
    ("2", "BM3", "es"): (45.92, 26.33, None, 26.37),
    ("2", "T3", "es"): (34.95, 26.33, None, 23.90),
    ("2", "T7", "es"): (39.96, 26.33, None, 25.13),
    ("2", "T24", "es"): (43.87, 26.33, None, 25.88),
    ("2", "BM3", "fr"): (46.25, 26.10, None, 26.19),
    ("2", "T3", "fr"): (35.93, 26.10, None, 23.77),
    ("2", "T7", "fr"): (40.51, 26.10, None, 24.14),
    ("2", "T24", "fr"): (44.55, 26.10, None, 25.70),
}

def eer_percent(positive, negative):
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    scores = np.unique(np.concatenate((positive, negative)))
    midpoints = (scores[:-1] + scores[1:]) / 2.0
    thresholds = np.sort(np.concatenate((scores, midpoints)))
    positive = np.sort(positive)
    negative = np.sort(negative)
    false_reject = np.searchsorted(positive, thresholds, side="right") / positive.size
    false_accept = (negative.size - np.searchsorted(negative, thresholds, side="right")) / negative.size
    chosen = int(np.argmin(np.abs(false_accept - false_reject)))
    return 100.0 * float(0.5 * (false_accept[chosen] + false_reject[chosen]))


def load_pool(directory: Path):
    utt_dir = directory / "utt-level"
    vectors = torch.load(utt_dir / "speaker_vectors.pt", map_location="cpu", weights_only=False).numpy()
    pool = {}
    for line in (utt_dir / "id2idx").open():
        utt, idx = line.split()
        pool[utt] = vectors[int(idx)]
    return pool


def load_utt2spk(directory: Path):
    utt_dir = directory / "utt-level"
    idx2spk = {}
    for line in (utt_dir / "idx2spk").open():
        idx, spk = line.split()
        idx2spk[int(idx)] = spk
    utt2spk = {}
    for line in (utt_dir / "id2idx").open():
        utt, idx = line.split()
        utt2spk[utt] = idx2spk[int(idx)]
    return utt2spk


def load_text(path: Path):
    scores = {}
    for line in path.open():
        enroll, trial, score = line.split()
        scores[(enroll, trial)] = float(score)
    return scores


def load_trials(path: Path):
    labels = {}
    for line in path.open():
        enroll, trial, label = line.split()[:3]
        labels[(enroll, trial)] = 1 if label == "target" else 0
    return labels


def acoustic_scores(model_dir: Path, enroll_name: str, trial_name: str, labels):
    enroll_dir = model_dir / "cosine_out" / "emb_xvect" / enroll_name
    trial_dir = model_dir / "cosine_out" / "emb_xvect" / trial_name
    enroll_pool = load_pool(enroll_dir)
    grouped = defaultdict(list)
    for utt, speaker in load_utt2spk(enroll_dir).items():
        grouped[speaker].append(enroll_pool[utt])
    means = {speaker: np.mean(vectors, axis=0) for speaker, vectors in grouped.items()}
    trial_pool = load_pool(trial_dir)
    speakers = sorted({enroll for enroll, _ in labels})
    utterances = sorted({trial for _, trial in labels})
    missing_speakers = [speaker for speaker in speakers if speaker not in means]
    missing_utterances = [utterance for utterance in utterances if utterance not in trial_pool]
    if missing_speakers or missing_utterances:
        raise KeyError(
            f"{model_dir.name}: missing speakers {len(missing_speakers)}, utterances {len(missing_utterances)}"
        )
    enroll = np.stack([means[speaker] for speaker in speakers])
    test = np.stack([trial_pool[utterance] for utterance in utterances])
    enroll = enroll / np.linalg.norm(enroll, axis=1, keepdims=True)
    test = test / np.linalg.norm(test, axis=1, keepdims=True)
    similarity = enroll @ test.T
    speaker_index = {speaker: i for i, speaker in enumerate(speakers)}
    utterance_index = {utterance: i for i, utterance in enumerate(utterances)}
    return {
        (enroll_id, trial_id): float(similarity[speaker_index[enroll_id], utterance_index[trial_id]])
        for enroll_id, trial_id in labels
    }


def pack(acoustic, text, labels):
    keys = [key for key in labels if key in acoustic and key in text]
    if len(keys) != len(labels):
        raise KeyError(f"missing paired scores: {len(labels) - len(keys)}")
    return (
        np.array([acoustic[key] for key in keys]),
        np.array([text[key] for key in keys]),
        np.array([labels[key] for key in keys], dtype=np.int8),
    )


def fuse(dev, test, balanced: bool, return_scores=False):
    scaler = StandardScaler()
    dev_norm = scaler.fit_transform(np.column_stack([dev[0], dev[1]]))
    test_norm = scaler.transform(np.column_stack([test[0], test[1]]))
    classifier = LogisticRegression(
        C=1e12,
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced" if balanced else None,
    )
    classifier.fit(dev_norm, dev[2])
    fused = classifier.decision_function(test_norm)
    eer = eer_percent(fused[test[2] == 1], fused[test[2] == 0])
    return (eer, fused) if return_scores else eer


def locations(track: str, system: dict, lang: str, split: str, text_mode: str = "asr_anon"):
    suffix = system["suffix"]
    if track == "1":
        model = ROOT / "exp" / f"asv_anon_{suffix}"
        prefix = f"libri_{split}"
        text_root = ROOT / "exp" / "att_text" / "results" / "track1"
    else:
        epoch = SYSTEMS["track2_epochs"][lang]
        model = ROOT / "exp" / f"asv_anon_track2_{epoch}_{lang}_{suffix}"
        prefix = f"{lang}_{split}"
        text_root = ROOT / "exp" / "att_text" / "results" / "track2"
    enroll = f"{prefix}_enrolls_{suffix}"
    trial = f"{prefix}_trials_mixed_{suffix}"
    if text_mode == "asr_anon":
        text_name = f"{prefix}_enrolls_asr_{suffix}-{prefix}_asr_{suffix}"
    else:
        text_name = f"{prefix}_enrolls-{prefix}_trials_mixed"
    text = text_root / text_name / "scores"
    trials = ROOT / "data" / f"{prefix}_trials_mixed" / "trials"
    return model, enroll, trial, text, trials


def split_arrays(track, system, lang, split, text_mode: str = "asr_anon"):
    model, enroll, trial, text_path, trial_path = locations(track, system, lang, split, text_mode)
    for path in (model, text_path, trial_path):
        if not path.exists():
            raise FileNotFoundError(path)
    labels = load_trials(trial_path)
    return pack(acoustic_scores(model, enroll, trial, labels), load_text(text_path), labels)


def cells(track=None, system_id=None):
    if system_id:
        track1 = [s for s in SYSTEMS["track1"] if system_id in (s["id"], s["suffix"])]
        track2 = [s for s in SYSTEMS["track2"] if system_id in (s["id"], s["suffix"])]
        if not track1 and not track2:
            raise SystemExit(f"unknown team id: {system_id}")
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from selected_systems import selection
        track1, track2 = selection(None)
    matched = False
    if track in (None, "1"):
        for system in track1:
            matched = True
            yield "1", system, ""
    if track in (None, "2"):
        for lang in ("en", "de", "es", "fr"):
            for system in track2:
                matched = True
                yield "2", system, lang
    if not matched:
        return


def write_split_csv(directory, header, test_rows, dev_rows, text_mode, cross=False):
    """Write separate dev/test CSVs using the existing EER columns."""
    stem = "article_eer_cross" if cross else "article_eer"
    if text_mode == "ref":
        stem += "_ref"
    for split, rows in (("test", test_rows), ("dev", dev_rows)):
        for track in sorted({row.split("\t", 1)[0] for row in rows}):
            path = Path(directory) / f"track{track}" / f"{stem}_{split}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header.split("\t"))
                writer.writerows(row.split("\t") for row in rows
                                 if row.split("\t", 1)[0] == track)
            print(f"wrote {path}")


def write_submission_scores(directory, track, system, lang, protocol, split,
                            text_mode, labels, branches):
    """Save baseline scores in trial order: enrollment ID, trial ID, score."""
    out = (Path(directory) / text_mode / f"track{track}" / system /
           (lang or "en") / protocol / split)
    keys = list(labels)
    for branch, values in branches.items():
        values = np.asarray(values)
        if values.shape != (len(keys),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {branch} scores for {out}")
    out.mkdir(parents=True, exist_ok=True)
    for branch, values in branches.items():
        with (out / f"{branch}.scores").open("w") as stream:
            for (enroll, trial), value in zip(keys, values):
                stream.write(f"{enroll} {trial} {float(value):.17g}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("1", "2"))
    parser.add_argument("--system", default=None, help="team id, for example T24")
    parser.add_argument("--text", choices=("ref", "asr_anon"), default="asr_anon")
    parser.add_argument("--csv-dir", default="results/reproduced",
                        help="directory containing track1/ and track2/ dev/test CSVs")
    parser.add_argument("--scores-dir", default="results/submission_scores",
                        help="directory for per-pair submission scores")
    args = parser.parse_args()
    rows = ["track\tid\tlang\tacoustic\tcontent\tmultimodal\tmultimodal_balanced\texpected_acoustic\texpected_content\texpected_multimodal"]
    chosen = list(cells(args.track, args.system))
    if not chosen:
        print("select does not include a system for this run")
        return
    dev_rows = []
    for track, system, lang in chosen:
        dev = split_arrays(track, system, lang, "dev", args.text)
        test = split_arrays(track, system, lang, "test", args.text)
        acoustic = eer_percent(test[0][test[2] == 1], test[0][test[2] == 0])
        content = eer_percent(test[1][test[2] == 1], test[1][test[2] == 0])
        plain = fuse(dev, test, balanced=False)
        balanced, test_fused = fuse(dev, test, balanced=True, return_scores=True)
        dev_acoustic = eer_percent(dev[0][dev[2] == 1], dev[0][dev[2] == 0])
        dev_content = eer_percent(dev[1][dev[2] == 1], dev[1][dev[2] == 0])
        dev_plain = fuse(dev, dev, balanced=False)
        dev_balanced, dev_fused = fuse(dev, dev, balanced=True, return_scores=True)
        for split, arrays, fused in (("dev", dev, dev_fused), ("test", test, test_fused)):
            labels = load_trials(locations(track, system, lang, split, args.text)[-1])
            write_submission_scores(
                ROOT / args.scores_dir, track, system["id"], lang, "full", split,
                args.text, labels,
                {"acoustic": arrays[0], "content": arrays[1], "multimodal_balanced": fused})
        # No independent development benchmark is supplied; expected columns stay empty.
        dev_rows.append(
            f"{track}\t{system['id']}\t{lang or 'en'}\t{dev_acoustic:.2f}\t{dev_content:.2f}\t"
            f"{dev_plain:.2f}\t{dev_balanced:.2f}\t\t\t"
        )
        expected = (EXPECTED_REF if args.text == "ref" else EXPECTED)[(track, system["id"], lang)]
        expected_multi = expected[3]
        row = (
            f"{track}\t{system['id']}\t{lang or 'en'}\t{acoustic:.2f}\t{content:.2f}\t"
            f"{plain:.2f}\t{balanced:.2f}\t{expected[0]:.2f}\t{expected[1]:.2f}\t{expected_multi:.2f}"
        )
        print(row)
        rows.append(row)
    write_split_csv(ROOT / args.csv_dir, rows[0], rows[1:], dev_rows, args.text)


if __name__ == "__main__":
    main()
