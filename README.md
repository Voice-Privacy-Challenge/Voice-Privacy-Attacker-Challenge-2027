# Recipe for the Second VoicePrivacy Attacker Challenge

Please visit the [challenge website](https://www.voiceprivacychallenge.org/) for more information about the Challenge.

This recipe provides the baseline acoustic, content and multimodal attackers for the anonymization systems described in the evaluation plan. Anonymization itself is not part of this recipe: both enrollment and trial audio are provided already anonymized.
The recipe reproduces the results in Tables 2 and 3 of the evaluation plan.

## Install

1. Clone this repository and enter it:  
    - `git clone https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Attacker-Challenge-2027.git`
    - `cd Voice-Privacy-Attacker-Challenge-2027`
2. `./00_install.sh`
3. `source env.sh`

`00_install.sh` installs the dependencies in this repository's own `venv/`.

`configs/systems.json` chooses which systems to download and score.

* `"select": "all"` uses every system.
* `"select": "T24"` uses T24 on each track that has it.
* `"select": "track1_T24"` uses only that Track 1 archive. `"select": "track2_BM3"` uses only that Track 2 archive.
* `./01_download.sh T24` uses T24 for that command and leaves `"select"` unchanged.

## Tracks

<details>
<summary><b>Track 1</b></summary>

Systems: T3, T24, T7, B5, T1, T13, T23.

1. Download data:

```bash
./01_download.sh
./01_download.sh T24
```

`01_download.sh` downloads each archive from the Duke Box shared link in [`configs/box_urls.env`](configs/box_urls.env). A completed file in `downloads/` is reused. A package that is already unpacked is skipped. The script checks both enrollment and trial ASR text for all selected systems and reports missing files; it does not automatically replace cached archives.

`common.tar.gz` contains shared trial lists, models and protocol data. Each system archive contains anonymized audio, acoustic scores, and ASR text for both enrollment and trials.

<details>
<summary>Package layout</summary>

Shared files include `exp/asv_ssl`, BGE heads in `exp/att_text/heads`, original-audio ASR text, and Track 2 cross-recording metadata in `corpora/<lang>/{dev,test}/segments.txt`.

System directories use team IDs. Track 1 ASR text is under `exp/asr/libri_<split>_{enrolls_asr,asr}_<id>/text`; Track 2 uses `exp/openai/whisper-large-v3/<lang>_<split>_{enrolls_asr,asr}_<id>/text`. ASR `results_<id>.csv` files contain WER results. Acoustic results are under `exp/asv_anon_<id>/` for Track 1 and `exp/asv_anon_track2_<epochs>_<lang>_<id>/` for Track 2.

</details>

The BGE encoder `BAAI/bge-m3` (revision `5617a9f`) is downloaded on the first content run. If a fine-tuned checkpoint is absent, `02_run_evaluation_track1.sh` trains it on this directory's anonymized training set. Set `retrain: true` in the eval config to train again over an existing checkpoint.

2. Run Track 1 (acoustic, content, and multimodal EER):

```bash
./02_run_evaluation_track1.sh
./02_run_evaluation_track1.sh T24
```

## Evaluation

1. **Acoustic EER.** `run_acoustic_eer.py` scores anon–anon trials with the semi-informed WavLM-ECAPA attacker. Track 1 uses one English model. Saved embeddings are reused.
2. **Content EER.** `run_content_eer.py` scores the same trials. `TEXT=asr` is the default for both tracks: enrollment and trial text are both obtained by ASR on each system's anonymized audio (`asr_anon`). Content EER is reported per system and, for Track 2, per language.
3. **Multimodal EER.** `run_multimodal_eer.py` z-normalizes the acoustic and content scores with development-set means and standard deviations, fits class-balanced logistic regression on the official development labels, and applies those weights to the evaluation trials.

`SKIP_ACOUSTIC=1` or `SKIP_CONTENT=1` skips a stage that has already been run. On the first run, do not skip either stage: fusion needs the generated scores and embeddings. Run Track 2 evaluation before cross-recording; missing acoustic embeddings cause cross-recording to fail without writing a summary. `GPU_IDS` selects the device (default `0`).

Optional: `TEXT=ref` selects reference text on both sides with matching benchmark values and a `_ref` suffix on default summary filenames. An explicit Python `--output` path is used as given. ASR remains the default.

## Results

Summary results: `exp/results_summary/track1/`

Please see the [results folder](./results/track1):

* [Track 1 EER table](./results/track1/article_eer.tsv)

</details>

<details>
<summary><b>Track 2</b></summary>

Systems: BM3, T3, T7, T24, each in English, German, Spanish, and French.

1. Download data:

```bash
./01_download.sh
./01_download.sh BM3
```

2. Run Track 2 (acoustic, content, and multimodal EER):

```bash
./02_run_evaluation_track2.sh
./02_run_evaluation_track2.sh T24
```

Track 2 uses a separate acoustic model per language (4 epochs for English, 10 for German, Spanish, and French).

Cross-recording is a separate protocol. It reads `trials_cross`, rebuilds enrollment from source recordings, and applies the Full development fusion unchanged:

```bash
./02_run_cross_recording_track2.sh
```

## Results

Summary results: `exp/results_summary/track2/`

Please see the [results folder](./results/track2):

* [Track 2 EER table](./results/track2/article_eer.tsv)
* [Cross-recording EER table](./results/track2/article_eer_cross.tsv)

</details>

## Development and test CSV files

The summary scripts also write separate CSV files using the same columns and ordering as the existing reference TSVs:

| Protocol | Development | Test |
|---|---|---|
| Track 1 Full | `results/track1/article_eer_dev.csv` | `results/track1/article_eer_test.csv` |
| Track 2 Full | `results/track2/article_eer_dev.csv` | `results/track2/article_eer_test.csv` |
| Track 2 cross-recording | `results/track2/article_eer_cross_dev.csv` | `results/track2/article_eer_cross_test.csv` |

The `expected_*` columns are empty for dev because no independent dev benchmark is supplied. Full dev fusion is fitted and evaluated on Full dev; cross-recording dev/test apply the Full-dev fusion without refitting. Cross-recording retains its original balanced-only fusion columns.

Each run writes the selected systems to these files, replacing previous CSVs for the selected tracks and protocol. Use `--csv-dir results/my_run` to keep a separate run. Explicit reference-text runs insert `_ref` before `_dev.csv` or `_test.csv`. The existing reference TSVs are unchanged; no combined `results/results.csv` is generated.

## Comparing reproduced results with the supplied results

The tables linked above under `results/track1/` and `results/track2/` preserve our completed ASR-text runs as reference results and are not overwritten by evaluation. New runs write separate summary files:

| Evaluation | Default output for a new run |
|---|---|
| Track 1 Full | `results/article_eer_track1.tsv` |
| Track 2 Full | `results/article_eer_track2.tsv` |
| Both tracks Full (`./02_run_evaluation.sh`) | The two files above, plus `results/article_eer.tsv` |
| One system Full (e.g. Track 1 T24) | `results/article_eer_track1_T24.tsv` |
| Track 2 cross-recording | `results/article_eer_track2_cross.tsv` |

Compare rows by `track`, `id`, and `lang`. The measured columns contain the new run's EERs; `expected_acoustic`, `expected_content`, and `expected_multimodal` contain the supplied ASR-text benchmark values. `multimodal_balanced` (`class_weight='balanced'`) is the baseline for both tracks in Tables 2 and 3; compare it with `expected_multimodal`. `multimodal` is unweighted fusion, reported for comparison only.

Repeating a run overwrites its default output file, but leaves the supplied reference tables unchanged. To keep several reproduced runs, use a distinct `--output` path when generating each summary from the computed scores, for example:

```bash
python run_multimodal_eer.py --track 1 --output results/my_run_01_track1.tsv
python run_cross_recording_eer.py --output results/my_run_01_track2_cross.tsv
```

Cross-recording uses the same default output filename even when selecting a single system; use `--output` to retain separate summaries. These options preserve summary tables, not separate copies of intermediate scores or embeddings.

Acoustic score files stay next to each attacker under `exp/asv_anon_*/`. Content scores are under `exp/att_text/results/`.

## Required disk space

Allow about **910 GB** for all systems, including retained download archives and evaluation outputs. After unpacking, deleting the archives in `downloads/` reduces this to about **530 GB**. Use `select` to download fewer systems.

<details>
<summary>Disk space by system</summary>

| Archive | Download (GB) | Unpacked (GB) |
|---|---:|---:|
| `common` (always downloaded) | 0.9 | – |
| **Track 1** | | |
| `track1_T3` | 35.6 | 42 |
| `track1_T24` | 35.5 | 35 |
| `track1_T7` | 34.0 | 43 |
| `track1_B5` | 36.5 | 44 |
| `track1_T1` | 36.7 | 44 |
| `track1_T13` | 35.5 | 105 |
| `track1_T23` | 40.8 | 44 |
| Track 1 total | **255** | **357** |
| **Track 2** | | |
| `track2_BM3` | 20.5 | 21 |
| `track2_T3` | 23.0 | 24 |
| `track2_T7` | 23.5 | 26 |
| `track2_T24` | 55.8 | 71 |
| Track 2 total | **123** | **142** |
| **All systems** | **379** | **499** |


Full evaluation adds about 34 GB in `exp/` for models, embeddings, transcripts and scores. Download archives are retained until you delete them.

</details>

## License

Copyright (C) 2026

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
