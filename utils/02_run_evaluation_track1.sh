#!/bin/bash
# Track 1: acoustic EER, content EER, then multimodal EER.
# configs/systems.json "select" chooses the systems: all, or one name such as T24.
# An argument overrides that setting:
#   ./02_run_evaluation_track1.sh T24
# SKIP_ACOUSTIC=1 or SKIP_CONTENT=1 skips that stage. Existing checkpoints are not retrained.
# TEXT=asr (default) uses ASR text from anonymized enrollment and trial audio.

set -euo pipefail
cd "$(dirname "$0")"
# micromamba's shell hook reads MAMBA_ROOT_PREFIX before it is set.
set +u
if [ -f env.sh ]; then
  # shellcheck disable=SC1091
  source env.sh
else
  echo "Run ./00_install.sh first."
  exit 1
fi
set -u

gpu=${GPU_IDS:-0}
teamid=${1:-}

SELECT_OVERRIDE="$teamid" python3 - << 'PY' || status=$?
import os, sys
sys.path.insert(0, "scripts")
from selected_systems import selection
override = os.environ.get("SELECT_OVERRIDE") or None
chosen, _ = selection(override)
if chosen:
    sys.exit(0)
sys.exit(2 if override else 3)
PY
status=${status:-0}
if [ "$status" -eq 3 ]; then
  echo "select does not include a Track 1 system"
  exit 0
fi
if [ "$status" -ne 0 ]; then
  echo "unknown track1 team id: $teamid" >&2
  exit 1
fi

if [ "${SKIP_ACOUSTIC:-0}" != 1 ]; then
  SELECT_OVERRIDE="$teamid" GPU="$gpu" python3 - << 'PY'
import json, subprocess, os, sys
sys.path.insert(0, "scripts")
from selected_systems import selection
override = os.environ.get("SELECT_OVERRIDE") or None
chosen, _ = selection(override)
env = os.environ.copy()
def run(config, suffix):
    overwrite = json.dumps({"anon_data_suffix": f"_{suffix}"})
    print(f"\n==== acoustic {config} {suffix} ====", flush=True)
    subprocess.run([
        "python3", "run_acoustic_eer.py",
        "--config", config,
        "--overwrite", overwrite,
        "--gpu_ids", os.environ["GPU"],
    ], check=True, env=env)
for system in chosen:
    run("configs/track1/eval_post.yaml", system["suffix"])
PY
fi

text=${TEXT:-asr}
case "$text" in
  ref) text_mode=ref ;;
  asr|asr_anon) text_mode=asr_anon ;;
  *) echo "TEXT must be ref or asr" >&2; exit 1 ;;
esac

if [ "${SKIP_CONTENT:-0}" != 1 ]; then
  if [ "$text_mode" = ref ]; then
    python3 run_content_eer.py --config configs/track1/eval_text.yaml --gpu_ids "$gpu" \
      --overwrite '{"anon_data_suffix": "", "enroll_text": "ref", "trial_text": ["ref"]}'
  else
    SELECT_OVERRIDE="$teamid" GPU="$gpu" python3 - << 'PY'
import json, subprocess, os, sys
sys.path.insert(0, "scripts")
from selected_systems import selection
override = os.environ.get("SELECT_OVERRIDE") or None
chosen, _ = selection(override)
for system in chosen:
    overwrite = json.dumps({
        "anon_data_suffix": f"_{system['suffix']}",
        "trial_text": ["asr_anon"],
        "enroll_text": "asr_anon",
    })
    print(f"\n==== content asr {system['suffix']} ====", flush=True)
    subprocess.run([
        "python3", "run_content_eer.py",
        "--config", "configs/track1/eval_text.yaml",
        "--overwrite", overwrite,
        "--gpu_ids", os.environ["GPU"],
    ], check=True)
PY
  fi
fi

if [ -n "$teamid" ]; then
  python3 run_multimodal_eer.py --track 1 --system "$teamid" --text "$text_mode"
else
  python3 run_multimodal_eer.py --track 1 --text "$text_mode"
fi
