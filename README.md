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

`00_install.sh` creates this repository's own `venv/` with Python 3.11, CUDA 12.8, PyTorch 2.8, SpeechBrain, and Transformers. Evaluation uses that environment.

`configs/systems.json` chooses which systems to download and score.

* `"select": "all"` uses every system.
* `"select": "T24"` uses T24 on each track that has it. T3, T7, and T24 are on both tracks, so this selects two archives. B5 is only on Track 1. BM3 is only on Track 2.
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

`01_download.sh` downloads each archive from the Duke Box shared link in [`configs/box_urls.env`](configs/box_urls.env). A completed file in `downloads/` is reused. A package that is already unpacked is skipped.

`common.tar.gz` is always fetched: original trial lists, `exp/asv_ssl`, the shared BGE heads in `exp/att_text/heads`, and the ASR transcripts of the original trial audio (`exp/asr/libri_{dev,test}_asr/text`). One content attacker is used for every anonymizer.

Each system archive contains the anonymized enrollment, trial, and training audio, the published anon–anon scores, and the ASR transcripts of that system's anonymized trial audio. Those transcripts are renamed to the team id, for example `exp/asr/libri_test_asr_T24/text`. `results_<id>.csv` in the same ASR directory is the WER table. `exp/asv_anon_<id>/` holds the EER, `scores`, and `results_<id>.csv`.

The BGE encoder `BAAI/bge-m3` (revision `5617a9f`) is downloaded on the first content run. If a fine-tuned checkpoint is absent, `02_run_evaluation_track1.sh` trains it on this directory's anonymized training set. Set `retrain: true` in the eval config to train again over an existing checkpoint.

2. Run Track 1 (acoustic, content, and multimodal EER):

```bash
./02_run_evaluation_track1.sh
./02_run_evaluation_track1.sh T24
```

## Evaluation

1. **Acoustic EER.** `run_acoustic_eer.py` scores anon–anon trials with the semi-informed WavLM-ECAPA attacker. Track 1 uses one English model. Saved embeddings are reused.
2. **Content EER.** `run_content_eer.py` scores the same trials. `TEXT=ref` uses the reference transcripts once for the track. `TEXT=asr` uses each system's anonymized enrollment and trial transcripts.
3. **Multimodal EER.** `run_multimodal_eer.py` z-normalizes the acoustic and content scores with development-set means and standard deviations, fits class-balanced logistic regression on the official development labels, and applies those weights to the evaluation trials.

`results/track1/article_eer.tsv` keeps both fusion fits. `multimodal_balanced` uses `class_weight='balanced'` and is the baseline fusion: it is the Track 1 column in Table 2 of the evaluation plan. `multimodal` is unweighted logistic regression, reported for comparison only.

`SKIP_ACOUSTIC=1` or `SKIP_CONTENT=1` skips a stage that has already been run. `GPU_IDS` selects the device (default `0`).

## Results

Summary results: `exp/results_summary/track1/`

Please see the [results folder](./results/track1):

* [Track 1 EER table](./results/track1/article_eer.tsv) for T3, T24, T7, B5, T1, T13, T23. Each row keeps the reproduced test EER next to the article value.

</details>

<details>
<summary><b>Track 2</b></summary>

Systems: BM3, T3, T7, T24, each in English, German, Spanish, and French.

1. Download data:

```bash
./01_download.sh
./01_download.sh BM3
```

`common.tar.gz` also contains `corpora/<lang>/{dev,test}/segments.txt` for cross-recording, and the ASR transcripts of the original trial audio (`exp/openai/whisper-large-v3/<lang>_{dev,test}_asr/text`).

Each system archive is split by language after unpacking, for example `exp/asv_anon_track2_4_en_T3/`. Anonymized trial transcripts are renamed to the team id, for example `exp/openai/whisper-large-v3/en_test_asr_T24/text`.

2. Run Track 2 (acoustic, content, and multimodal EER):

```bash
./02_run_evaluation_track2.sh
./02_run_evaluation_track2.sh T24
```

Track 2 uses a separate acoustic model per language (4 epochs for English, 10 for German, Spanish, and French). `multimodal_balanced` is the Track 2 column in Table 3.

Cross-recording is a separate protocol. It reads `trials_cross`, rebuilds enrollment from source recordings, and applies the Full development fusion unchanged:

```bash
./02_run_cross_recording_track2.sh
```

A single system can be run on its own:

```bash
python run_acoustic_eer.py --config configs/track2/eval_post_en.yaml \
  --overwrite '{"anon_data_suffix": "_BM3"}'
python run_content_eer.py --config configs/track2/eval_text.yaml
python run_multimodal_eer.py
```

## Results

Summary results: `exp/results_summary/track2/`

Please see the [results folder](./results/track2):

* [Track 2 EER table](./results/track2/article_eer.tsv) for BM3, T3, T7, T24 in English, German, Spanish, and French
* [Cross-recording EER table](./results/track2/article_eer_cross.tsv)

</details>

`./02_run_evaluation.sh` runs both tracks, then writes the combined `results/article_eer.tsv`. The last three columns are the test EERs printed in the article. Acoustic score files stay next to each attacker under `exp/asv_anon_*/`. Content scores are under `exp/att_text/results/`.

## Required disk space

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

Running the full evaluation (both tracks) adds about 34 GB in `exp/` (models, embeddings, transcripts and scores).

**Total disk space for everything: about 910 GB**, of which 379 GB are the archives kept in `downloads/`. 
The archives are **not** deleted after unpacking. 
Once everything is unpacked, you can delete them yourself to bring this down to about 530 GB.

To download only some systems, see the `"select"` options above. 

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
