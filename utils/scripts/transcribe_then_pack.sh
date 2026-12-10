#!/bin/bash
# Run in tmux. Both GPUs transcribe the missing enrollment text. Packing starts
# after both finish successfully. Already written lines are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
# micromamba's shell hook reads MAMBA_ROOT_PREFIX before it is set.
set +u
source env.sh
set -u
export PYTHONUNBUFFERED=1

CUDA_VISIBLE_DEVICES=0 python scripts/transcribe_missing_asr.py --gpu 0 --shard 0/2 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 python scripts/transcribe_missing_asr.py --gpu 0 --shard 1/2 &
pid1=$!

fail=0
wait "$pid0" || fail=1
wait "$pid1" || fail=1
if [ "$fail" -ne 0 ]; then
  echo "transcription failed; packing was not started" >&2
  exit 1
fi
python scripts/pack_systems.py
