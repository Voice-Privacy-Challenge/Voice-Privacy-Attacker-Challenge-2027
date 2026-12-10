#!/bin/bash
# Track 2 cross-recording EER. Reads trials_cross, rebuilds enrollment from
# source recordings, and applies the Full development fusion unchanged.
# configs/systems.json "select" chooses the system. An argument overrides it:
#   ./02_run_cross_recording_track2.sh
#   ./02_run_cross_recording_track2.sh T24
# TEXT=ref (default) or TEXT=asr. TEXT=asr reads anonymized enrollment and trial transcripts.
set -euo pipefail
cd "$(dirname "$0")"
set +u
if [ -f env.sh ]; then
  # shellcheck disable=SC1091
  source env.sh
else
  echo "Run ./00_install.sh first."
  exit 1
fi
set -u
text=${TEXT:-ref}
case "$text" in
  ref) text_mode=ref ;;
  asr|asr_anon) text_mode=asr_anon ;;
  *) echo "TEXT must be ref or asr" >&2; exit 1 ;;
esac
python3 run_cross_recording_eer.py --text "$text_mode" ${1:+--system "$1"}
