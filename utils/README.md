# Attacker recipe for the Second VoicePrivacy Attacker Challenge

Acoustic, content, and multimodal attackers for the anonymization systems in the article. Anonymization itself is not part of this recipe. The evaluation follows the VoicePrivacy 2026 layout: install, download, then run.

The numbers reproduced here are the **official full trial lists** in Tables 2 and 3. Enrollment and trial audio are both anonymized. By default, content scores use ASR transcripts of anonymized enrollment and trial audio and the BGE attacker from [Voice-Privacy-Challenge-2026@e1bf9c9](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026/commit/e1bf9c982348ff78e3694a27a0e358c728281a49). `TEXT=asr` is the default. The cross-recording lists are a separate Track 2 protocol. `02_run_evaluation.sh` scores the full lists only. `./02_run_cross_recording_track2.sh` reads `trials_cross`, rebuilds enrollment from source recordings, and applies the Full development fusion unchanged.

## Systems

Track 1: T3, T24, T7, B5, T1, T13, T23.

Track 2: BM3, T3, T7, T24, each in English, German, Spanish, and French.

Unpacked directories use the team id in `configs/systems.json` (`suffix`). `source_suffix` is only the name of that system in the VoicePrivacy 2026 checkout that the archives were built from.

`configs/systems.json` has `"select": "all"`. That downloads every anonymized archive and scores every system. Set it to one team id, such as `"T24"` or `"BM3"`, to download and score only that system. `T3`, `T7`, and `T24` exist on both tracks, so the team id selects both archives. `track1_T24` or `track2_BM3` selects one archive. A name on the command line overrides `select`.

## Install

```bash
./00_install.sh
source env.sh
```

This creates this repository's own `venv/` with Python 3.11, CUDA 12.8, PyTorch 2.8, SpeechBrain, and Transformers. Evaluation uses that environment.

## Download

```bash
./01_download.sh
./01_download.sh T24
```

`01_download.sh` downloads each archive from the Duke Box shared link in [`configs/box_urls.env`](configs/box_urls.env). A completed file in `downloads/` is reused. A package that is already unpacked is skipped.

1. `common.tar.gz`: original trial lists, `exp/asv_ssl`, the shared BGE heads in `exp/att_text/heads`, `corpora/<lang>/{dev,test}/segments.txt` for Track 2 cross-recording, and the ASR transcripts of the original trial audio. Track 1 is `exp/asr/libri_{dev,test}_asr/text`. Track 2 is `exp/openai/whisper-large-v3/<lang>_{dev,test}_asr/text`. One content attacker is used for every anonymizer.
2. One archive per system: anonymized enrollment, trial, and training audio, the published anon–anon scores, and the ASR transcripts of that system's anonymized trial audio. Those transcripts are renamed to the team id, for example `exp/asr/libri_test_asr_T24/text` and `exp/openai/whisper-large-v3/en_test_asr_T24/text`. `results_<id>.csv` in the same ASR directory is the WER table. `exp/asv_anon_<id>/` holds the EER, `scores`, and `results_<id>.csv`. Track 2 is split by language, for example `exp/asv_anon_track2_4_en_T3/`. `exp/result_for_rank_<id>` and `exp/results_summary/<track>/` hold the rank file, and the submission archive when one was published. These directories do not contain checkpoints.

The BGE encoder `BAAI/bge-m3` (revision `5617a9f`) is downloaded on the first content run.

If a fine-tuned checkpoint is absent, `02_run_evaluation.sh` trains it on this directory's anonymized training set. Set `retrain: true` in the eval config to train again over an existing checkpoint.

## Evaluation

```bash
./02_run_evaluation_track1.sh
./02_run_evaluation_track2.sh
./02_run_evaluation_track1.sh T24
```

`./02_run_evaluation.sh` runs both, then writes the combined table.

The three stages are:

1. **Acoustic EER.** `run_acoustic_eer.py` scores anon–anon trials with the semi-informed WavLM-ECAPA attacker. Track 1 uses one English model. Track 2 uses a separate model per language (4 epochs for English, 10 for German, Spanish, and French). Saved embeddings are reused.
2. **Content EER.** `run_content_eer.py` scores the same trials. `TEXT=asr` is the default and uses each system's anonymized enrollment and trial transcripts, once per system.
3. **Multimodal EER.** `run_multimodal_eer.py` z-normalizes the acoustic and content scores with development-set means and standard deviations, fits logistic regression on the official development labels, and applies those weights to the evaluation trials.

The Full dev/test CSVs have both fusion fits. `multimodal_balanced` uses `class_weight='balanced'` and is the baseline for both tracks. `multimodal` is unweighted logistic regression, reported for comparison only.

`SKIP_ACOUSTIC=1` or `SKIP_CONTENT=1` skips a stage that has already been run. On the first run, do not skip either stage: fusion needs the generated scores and embeddings. Run Track 2 evaluation before cross-recording; missing acoustic embeddings cause cross-recording to fail without writing a summary. `GPU_IDS` selects the device (default `0`).

A single system can be run on its own:

```bash
./02_run_evaluation_track2.sh BM3
```

## Development and test CSV files

The summary scripts also write separate CSV files with the existing EER column names and ordering:

| Protocol | Development | Test |
|---|---|---|
| Track 1 Full | `results/track1/article_eer_dev.csv` | `results/track1/article_eer_test.csv` |
| Track 2 Full | `results/track2/article_eer_dev.csv` | `results/track2/article_eer_test.csv` |
| Track 2 cross-recording | `results/track2/article_eer_cross_dev.csv` | `results/track2/article_eer_cross_test.csv` |

The `expected_*` columns are empty for dev because no independent dev benchmark is supplied. Full dev fusion is fitted and evaluated on Full dev; cross-recording dev/test apply the Full-dev fusion without refitting. Cross-recording retains its original balanced-only fusion columns.

Each run writes the selected systems to these files, replacing previous CSVs for the selected tracks and protocol. Use `--csv-dir results/my_run` to keep a separate run. Explicit reference-text runs insert `_ref` before `_dev.csv` or `_test.csv`. Only separate dev/test CSVs are written; no TSV or combined CSV summary is generated.

## Preparing a submission

The Full and cross-recording summary scripts save per-pair scores as well as EER CSVs. Scores are written under `results/submission_scores/asr_anon/track<id>/<system>/<language>/<protocol>/<split>/`, with `acoustic.scores`, `content.scores` and `multimodal_balanced.scores`. Each file has no header and three space-separated fields: `enrollment_speaker_id trial_utterance_id score`. Higher scores indicate the same speaker. The submitted baseline fusion is class-balanced; unweighted Full fusion remains a comparison EER only.

After running evaluation, export all selected Full and cross-recording scores and package them:

```bash
source env.sh
python run_multimodal_eer.py --csv-dir results/my_run
python run_cross_recording_eer.py --csv-dir results/my_run
python scripts/package_submission.py --team TEAM --attacker baseline
```

For a Track 1-only submission, omit the cross-recording command and pass `--track 1` to the packager. `--system` overrides `configs/systems.json` selection; use `--system all` to package all systems. Each entered Track 2 system must cover all four languages, both protocols and both splits. Subsets of target systems are allowed, but an overall track rank requires all target systems.

The packager checks exact trial coverage, duplicate/extra pairs and finite scores, recomputes EERs from the submitted scores, and writes one `results/submissions/TEAM_baseline_asr_anon.tar.gz` with separate Track directories, per-track `eer.csv` files and a manifest. Existing archives are not overwritten; choose another `--output` for a new submission. These archives are generated locally, not uploaded automatically. `scripts/pack_systems.py` builds organizer data archives and is unrelated to submissions.

The default `--branches acoustic content multimodal_balanced` packages the multimodal baseline and its two branches. A single-branch attacker can use `--branches acoustic` or `--branches content`; custom attackers must place their three-column scores in the same layout and list their final score and all separable branch names with `--branches`. Use the same `--scores-dir` for exporting and packaging a separate run. `--text ref` selects a separate, optional non-ranked condition; do not mix it with main-condition scores.

## Results

Summary files are written to `exp/results_summary/`. Acoustic score files stay next to each attacker under `exp/asv_anon_*/`. Content scores are under `exp/att_text/results/`. Results are written to the dev/test CSVs listed above. The `expected_*` columns contain test benchmark EERs and are empty for dev.

Both tracks default to `TEXT=asr`: content scoring uses ASR text from anonymized enrollment and trial audio (`asr_anon`) on both sides. Content EER is reported per system and, for Track 2, per language.

Explicitly selecting `TEXT=ref` uses reference text on both sides and the corresponding benchmark values. ASR remains the default. Summary filenames insert `_ref` before `_dev.csv` or `_test.csv` for this optional condition.

The download script checks enrollment and trial ASR text for all selected systems, including previously unpacked systems. If files are missing, it reports their paths and asks for updated archives; it does not automatically replace cached archives.
