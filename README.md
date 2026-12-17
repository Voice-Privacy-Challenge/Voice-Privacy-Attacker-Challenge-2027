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

* `"select": "all"` uses every system (by default).
* `"select": "T24"` uses T24 on each track that has it.
* `"select": "track1_T24"` uses only that Track 1 archive. `"select": "track2_BM3"` uses only that Track 2 archive.
* `./01_download.sh T24` uses T24 for that command and leaves `"select"` unchanged.

## Tracks

<details>
<summary><b>Track 1</b></summary>

Systems: T3, T24, T7, B5, T1, T13, T23.

### 1. Download data:

```bash
# download packages specified by configs/systems.json; it downloads all the packages by default
./01_download.sh

# or, download the package for a specific anonymization system
./01_download.sh T24
```

`01_download.sh` downloads each archive from the Duke Box shared link in [`configs/box_urls.env`](configs/box_urls.env). A completed file in `downloads/` is reused. A package that is already unpacked is skipped. The script checks both enrollment and trial ASR text for all selected systems and reports missing files; it does not automatically replace cached archives.

`common.tar.gz` contains shared trial lists, models and protocol data. Each system archive contains anonymized audio, acoustic scores, and ASR text for both enrollment and trials.

<details>
<summary>Package layout</summary>

Shared files include `exp/asv_ssl`, BGE heads in `exp/att_text/heads`, original-audio ASR text, and Track 2 cross-recording metadata in `corpora/<lang>/{dev,test}/segments.txt`.

System directories use team IDs. Track 1 ASR text is under `exp/asr/libri_<split>_{enrolls_asr,asr}_<id>/text`; Track 2 uses `exp/openai/whisper-large-v3/<lang>_<split>_{enrolls_asr,asr}_<id>/text`. ASR `results_<id>.csv` files contain WER results. Acoustic results are under `exp/asv_anon_<id>/` for Track 1 and `exp/asv_anon_track2_<epochs>_<lang>_<id>/` for Track 2.


The BGE encoder `BAAI/bge-m3` (revision `5617a9f`) is downloaded on the first content run. If a fine-tuned checkpoint is absent, `02_run_evaluation_track1.sh` trains it on this directory's anonymized training set. Set `retrain: true` in the eval config to train again over an existing checkpoint.

</details>


### 2. Run Track 1 (acoustic, content, and multimodal EER)

```bash
# Run the attacker on track 1 systems (by default)  
./02_run_evaluation_track1.sh

# Run the attacker on track 1 T24 system
./02_run_evaluation_track1.sh T24
```

<details>
<summary>Details on Evaluation</summary>

1. **Acoustic EER.** `run_acoustic_eer.py` scores anon–anon trials with the semi-informed WavLM-ECAPA attacker. Track 1 uses one English model. Saved embeddings are reused.
2. **Content EER.** `run_content_eer.py` scores the same trials. `TEXT=asr` is the default for both tracks: enrollment and trial text are both obtained by ASR on each system's anonymized audio (`asr_anon`). Content EER is reported per system and, for Track 2, per language.
3. **Multimodal EER.** `run_multimodal_eer.py` z-normalizes the acoustic and content scores with development-set means and standard deviations, fits class-balanced logistic regression on the official development labels, and applies those weights to the evaluation trials.

`SKIP_ACOUSTIC=1` or `SKIP_CONTENT=1` skips a stage that has already been run. On the first run, do not skip either stage: fusion needs the generated scores and embeddings. Run Track 2 evaluation before cross-recording; missing acoustic embeddings cause cross-recording to fail without writing a summary. `GPU_IDS` selects the device (default `0`).

Optional: `TEXT=ref` selects reference text on both sides with matching benchmark values and `_ref` before `_dev.csv` or `_test.csv` in summary filenames. ASR remains the default.

</details>

### 3. Check result 

After evaluation, check the development and test EER CSVs in `results/reproduced/track1/`. The supplied baseline CSVs are in `results/track1/`.

</details>

<details>
<summary><b>Track 2</b></summary>

Systems: BM3, T3, T7, T24, each in English, German, Spanish, and French.

### 1. Download data

```bash
# download packages specified by configs/systems.json; it downloads all the packages by default
./01_download.sh

# or, download the package for a specific anonymization system
./01_download.sh BM3
```

### 2. Run Track 2 (acoustic, content, and multimodal EER):

```bash
# run evaluation on all the anonymization systems
./02_run_evaluation_track2.sh

# run evaluation on a specific anonymization system
./02_run_evaluation_track2.sh BM3
```

Track 2 uses a separate acoustic model per language (4 epochs for English, 10 for German, Spanish, and French).

Cross-recording is a separate protocol. It reads `trials_cross`, rebuilds enrollment from source recordings, and applies the Full development fusion unchanged:

```bash
./02_run_cross_recording_track2.sh
```

### 3. Check Results

After evaluation, check the development and test EER CSVs in `results/reproduced/track2/`. Cross-recording results are written to the same directory with `article_eer_cross_` as the filename prefix. The supplied baseline CSVs are in `results/track2/`.


</details>


## Development and test CSV files

The summary scripts also write separate CSV files with the existing EER column names and ordering:

| Protocol | Development | Test |
|---|---|---|
| Track 1 Full | `results/track1/article_eer_dev.csv` | `results/track1/article_eer_test.csv` |
| Track 2 Full | `results/track2/article_eer_dev.csv` | `results/track2/article_eer_test.csv` |
| Track 2 cross-recording | `results/track2/article_eer_cross_dev.csv` | `results/track2/article_eer_cross_test.csv` |

The `expected_*` columns are empty for dev because no independent dev benchmark is supplied. Full dev fusion is fitted and evaluated on Full dev; cross-recording dev/test apply the Full-dev fusion without refitting. Cross-recording retains its original balanced-only fusion columns.

Each run writes the selected systems to these files, replacing previous CSVs for the selected tracks and protocol. Use `--csv-dir results/my_run` to keep a separate run. Explicit reference-text runs insert `_ref` before `_dev.csv` or `_test.csv`. Only separate dev/test CSVs are written; no TSV or combined CSV summary is generated.

## Comparing reproduced results with the supplied results

The tables linked above under `results/track1/` and `results/track2/` contain our completed ASR-text results. Runs update the dev/test CSVs by default; use `--csv-dir results/my_run` to preserve the supplied CSVs.
Compare rows by `track`, `id`, and `lang`. The measured columns contain the new run's EERs; `expected_acoustic`, `expected_content`, and `expected_multimodal` contain the supplied ASR-text benchmark values. `multimodal_balanced` (`class_weight='balanced'`) is the baseline for both tracks in Tables 2 and 3; compare it with `expected_multimodal`. `multimodal` is unweighted fusion, reported for comparison only.

Repeating a run overwrites its default outputs. To keep several reproduced runs, specify a separate `--csv-dir`, for example:

```bash
python run_multimodal_eer.py --track 1 --csv-dir results/my_run_01
python run_cross_recording_eer.py --csv-dir results/my_run_01
```

A single-system run replaces the selected track/protocol CSVs with that system's rows. Use a separate `--csv-dir` to preserve the complete tables. This option preserves summary tables, not separate copies of intermediate scores or embeddings.

Acoustic score files stay next to each attacker under `exp/asv_anon_*/`. Content scores are under `exp/att_text/results/`.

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

## Required disk space

Allow about **910 GB** for all systems, including retained download archives and evaluation outputs. After unpacking, deleting the archives in `downloads/` reduces this to about **530 GB**. Use `select` to download fewer systems.

<details>
<summary>Disk space by system</summary>

The following archive files will be downloaded and stored in `./downloads`.

You can verify the md5sum result by `md5sum downloads/*.tar.gz`.


| Archive (tar.gz) | Download (GB) | md5sum | Unpacked (GB) |
|---|---:|---:|---:|
| `common` (always downloaded) | 0.9 | `0aaeb11c31bc95c4a616d1138b8d0316` | – |
| **Track 1** | | |
| `track1_T3` | 35.6 | `2d727aef321ee972824a51f85b947ce6` |  42 |
| `track1_T24` | 35.5 | `ec4f2ea6108e10226ea8fe8d44f5062b` | 35 |
| `track1_T7` | 34.0 | `9f9bd6000497cd8b24f616e6b27ca05a` | 43 |
| `track1_B5` | 36.5 | `2315d0afd6d2c5de5c837620659f9f7b` | 44 |
| `track1_T1` | 36.7 | `0ef0015e0074bc740650f505057b40b3` | 44 |
| `track1_T13` | 35.5 | `595b886b83a5a54662952f8cd0a67b78` | 105 |
| `track1_T23` | 40.8 | `fccb74449e5c48de8a0de3825d4410b4` | 44 |
| Track 1 total | **255** ||  **357** |
| **Track 2** | | | |
| `track2_BM3` | 20.5 | `250b2880665fca67dea138b19a79c648` | 21 |
| `track2_T3` | 23.0 | `dfacf400a1e45dc3efb44b7c84399ce2` | 24 |
| `track2_T7` | 23.5 | `ddaf17cf93e6d22c27b0f63b35b4fc52` | 26 |
| `track2_T24` | 55.8 | `45be63fa43456efba193db038885cd0f` | 71 |
| Track 2 total | **123**  | | **142** |
| **All systems** | **379** | |  **499** |


Full evaluation adds about 34 GB in `exp/` for models, embeddings, transcripts and scores. Download archives are retained until you delete them.

</details>

## License

Copyright (C) 2026 VoicePrivacy Organizing Team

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
