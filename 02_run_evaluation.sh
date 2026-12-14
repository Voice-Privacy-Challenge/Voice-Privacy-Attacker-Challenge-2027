#!/bin/bash
# Acoustic EER, content EER, then multimodal EER, for both tracks.
# SKIP_ACOUSTIC=1 or SKIP_CONTENT=1 is passed through to each track script.
# TEXT=asr (default) uses ASR text from anonymized enrollment and trial audio.

set -euo pipefail
cd "$(dirname "$0")"
set +u
if [ -f env.sh ]; then
  source env.sh
else
  echo "Run ./00_install.sh first." >&2
  exit 1
fi
set -u
export TEXT=${TEXT:-asr}
bash ./02_run_evaluation_track1.sh
bash ./02_run_evaluation_track2.sh
case "$TEXT" in
  ref) text_mode=ref ;;
  asr|asr_anon) text_mode=asr_anon ;;
  *) echo "TEXT must be ref or asr" >&2; exit 1 ;;
esac
python3 run_multimodal_eer.py --text "$text_mode"
