#!/bin/bash
# Replace the checkpoint archives with tar.gz files whose exp holds EER, scores, and results.
set -euo pipefail
cd /app/raid/vpc/Voice-Privacy-Attacker-Challenge-2027
echo "repack started $(date -Is)"
rm -f /app/raid/vpc/attacker-packs/*.tar /app/raid/vpc/attacker-packs/*.tar.gz /app/raid/vpc/attacker-packs/*.done
python3 -u scripts/pack_systems.py
echo "repack finished $(date -Is)"
ls -lh /app/raid/vpc/attacker-packs
