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

`results/article_eer.tsv` has both fusion fits. `multimodal_balanced` uses `class_weight='balanced'` and is the baseline for both tracks. `multimodal` is unweighted logistic regression, reported for comparison only.

`SKIP_ACOUSTIC=1` or `SKIP_CONTENT=1` skips a stage that has already been run. On the first run, do not skip either stage: fusion needs the generated scores and embeddings. Run Track 2 evaluation before cross-recording; missing acoustic embeddings cause cross-recording to fail without writing a summary. `GPU_IDS` selects the device (default `0`).

A single system can be run on its own:

```bash
./02_run_evaluation_track2.sh BM3
```

## Development and test CSV files

The summary scripts also write separate CSV files using the same columns and ordering as the existing reference TSVs:

| Protocol | Development | Test |
|---|---|---|
| Track 1 Full | `results/track1/article_eer_dev.csv` | `results/track1/article_eer_test.csv` |
| Track 2 Full | `results/track2/article_eer_dev.csv` | `results/track2/article_eer_test.csv` |
| Track 2 cross-recording | `results/track2/article_eer_cross_dev.csv` | `results/track2/article_eer_cross_test.csv` |

The `expected_*` columns are empty for dev because no independent dev benchmark is supplied. Full dev fusion is fitted and evaluated on Full dev; cross-recording dev/test apply the Full-dev fusion without refitting. Cross-recording retains its original balanced-only fusion columns.

Each run writes the selected systems to these files, replacing previous CSVs for the selected tracks and protocol. Use `--csv-dir results/my_run` to keep a separate run. Explicit reference-text runs insert `_ref` before `_dev.csv` or `_test.csv`. The existing reference TSVs are unchanged; no combined `results/results.csv` is generated.

## Results

Summary files are written to `exp/results_summary/`. Acoustic score files stay next to each attacker under `exp/asv_anon_*/`. Content scores are under `exp/att_text/results/`. Each track writes `results/article_eer_track1.tsv` or `results/article_eer_track2.tsv`. `./02_run_evaluation.sh` also writes the combined `results/article_eer.tsv`. The last three columns are the test EERs printed in the article.

Both tracks default to `TEXT=asr`: content scoring uses ASR text from anonymized enrollment and trial audio (`asr_anon`) on both sides. Content EER is reported per system and, for Track 2, per language.

Explicitly selecting `TEXT=ref` uses reference text on both sides and the corresponding benchmark values. ASR remains the default. The default summary filename gains a `_ref` suffix for this optional condition; an explicit Python `--output` path is used as given.

The download script checks enrollment and trial ASR text for all selected systems, including previously unpacked systems. If files are missing, it reports their paths and asks for updated archives; it does not automatically replace cached archives.
