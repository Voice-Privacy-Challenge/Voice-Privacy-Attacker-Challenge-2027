#!/bin/bash
# Download common.tar.gz, then one archive per system.
# common is always fetched. configs/systems.json "select" chooses which system
# archives: all (default), a team id such as T24, or one archive such as track1_T24.
# An argument overrides it:
#   ./01_download.sh
#   ./01_download.sh B5
# Each archive comes from its Duke Box shared link in configs/box_urls.env.
# A package that is already unpacked is skipped.

set -euo pipefail
cd "$(dirname "$0")"

CACHE=${CACHE:-$PWD/downloads}
mkdir -p "$CACHE" exp/.unpacked

box_url() {
  local key
  key=$(printf '%s_URL' "$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')")
  sed -n "s/^${key}=//p" configs/box_urls.env | head -1 | tr -d "\"'" | tr -d '[:space:]'
}

fetch_box() {
  local url=$1 dest=$2
  local page shared file_id host
  page=$(mktemp)
  host=$(curl -fsSL -A 'Mozilla/5.0' -o "$page" -w '%{url_effective}' "$url")
  host=$(python3 -c 'import sys; from urllib.parse import urlparse; print(urlparse(sys.argv[1]).netloc)' "$host")
  shared=${url%/}
  shared=${shared##*/}
  shared=${shared%%\?*}
  file_id=$(python3 - "$page" << 'PY'
import re, sys
html = open(sys.argv[1], errors="replace").read()
match = re.search(r'"itemID"\s*:\s*(\d+)', html) or re.search(r'"typedID"\s*:\s*"f_(\d+)"', html)
if not match:
    sys.exit("Box share page has no file id")
print(match.group(1))
PY
)
  rm -f "$page"
  echo "download ${url}" >&2
  curl -fL --retry 8 --retry-all-errors -A 'Mozilla/5.0' \
    -o "$dest" \
    "https://${host}/index.php?rm=box_download_shared_file&shared_name=${shared}&file_id=f_${file_id}"
}

fetch() {
  local name=$1
  local archive="$CACHE/$name.tar.gz"
  local url
  if [ -f "$archive" ]; then
    echo "$archive"
    return
  fi
  url=$(box_url "$name")
  if [ -z "$url" ]; then
    echo "Set ${name^^}_URL in configs/box_urls.env" >&2
    exit 1
  fi
  fetch_box "$url" "$archive.partial"
  mv "$archive.partial" "$archive"
  echo "$archive"
}

unpack() {
  local name=$1
  shift
  local stamp="exp/.unpacked/$name"
  local ready=1
  local marker
  for marker in "$@"; do
    if [ ! -e "$marker" ]; then
      ready=0
      break
    fi
  done
  if [ -f "$stamp" ] || [ "$ready" -eq 1 ]; then
    echo "skip  $name"
    return
  fi
  local archive
  archive=$(fetch "$name")
  echo "extract $archive"
  tar -xf "$archive" -C "$PWD"
  touch "$stamp"
}

# Shared trial lists, reference transcripts, WavLM, BGE heads, cross-recording segments, and original-audio ASR transcripts.
unpack common \
  data/libri_test_trials_mixed/trials \
  data/en_test_trials_mixed/trials \
  exp/asv_ssl/WavLM-Large.pt \
  exp/att_text/heads/libri/head.json \
  corpora/en/dev/segments.txt \
  exp/asr/libri_test_asr/text \
  exp/openai/whisper-large-v3/en_test_asr/text

SELECT=${1:-}
python3 scripts/selected_systems.py ${SELECT:+--system "$SELECT"} >/dev/null
want() {
  python3 scripts/selected_systems.py ${SELECT:+--system "$SELECT"} --match "$1"
}

want track1_T3 && unpack track1_T3 data/train-clean-360_T3/wav.scp exp/asv_anon_T3/results_T3.csv
want track1_T24 && unpack track1_T24 data/train-clean-360_T24/wav.scp exp/asv_anon_T24/results_T24.csv
want track1_T7 && unpack track1_T7 data/train-clean-360_T7/wav.scp exp/asv_anon_T7/results_T7.csv
want track1_B5 && unpack track1_B5 data/train-clean-360_B5/wav.scp exp/asv_anon_B5/results_B5.csv
want track1_T1 && unpack track1_T1 data/train-clean-360_T1/wav.scp exp/asv_anon_T1/results_T1.csv
want track1_T13 && unpack track1_T13 data/train-clean-360_T13/wav.scp exp/asv_anon_T13/results_T13.csv
want track1_T23 && unpack track1_T23 data/train-clean-360_T23/wav.scp exp/asv_anon_T23/results_T23.csv

want track2_BM3 && unpack track2_BM3 data/train_english_BM3/wav.scp exp/asv_anon_track2_4_en_BM3/results_BM3.csv
want track2_T3 && unpack track2_T3 data/train_english_T3/wav.scp exp/asv_anon_track2_4_en_T3/results_T3.csv
want track2_T7 && unpack track2_T7 data/train_english_T7/wav.scp exp/asv_anon_track2_4_en_T7/results_T7.csv
want track2_T24 && unpack track2_T24 data/train_english_T24/wav.scp exp/asv_anon_track2_4_en_T24/results_T24.csv

# Old extraction stamps do not guarantee that both ASR sides are present.
python3 - "$SELECT" << 'PY_CHECK_ASR'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from selected_systems import selection
track1, track2 = selection(sys.argv[1] or None)
missing = []
for systems, languages, base in (
    (track1, ("libri",), Path("exp/asr")),
    (track2, ("en", "de", "es", "fr"), Path("exp/openai/whisper-large-v3")),
):
    for system in systems:
        for language in languages:
            for split in ("dev", "test"):
                for side in ("enrolls_asr", "asr"):
                    path = base / f"{language}_{split}_{side}_{system['suffix']}" / "text"
                    if not path.is_file():
                        missing.append(str(path))
if missing:
    sys.exit("Missing ASR transcripts:\n" + "\n".join(missing) +
             "\nInstall updated system archives containing both enrollment and trial ASR text before evaluation. "
             "Existing download caches and extraction stamps do not verify these files.")
PY_CHECK_ASR

echo "Download finished."
