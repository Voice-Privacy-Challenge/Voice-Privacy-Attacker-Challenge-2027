#!/bin/bash
# Replace each uncompressed archive in attacker-packs with gzip. The .tar is
# removed only after that archive's .tar.gz is complete.
set -euo pipefail
cd /app/raid/vpc/attacker-packs
echo "gzip started $(date -Is)"
shopt -s nullglob
for tarfile in *.tar; do
  gz="${tarfile}.gz"
  if [ -f "$gz" ]; then
    rm -f "$gz"
  fi
  echo "gzip $tarfile $(date -Is) $(du -h "$tarfile" | awk '{print $1}')"
  if command -v pigz >/dev/null 2>&1; then
    pigz -p 16 "$tarfile"
  else
    gzip "$tarfile"
  fi
  echo "done $gz $(du -h "$gz" | awk '{print $1}') $(date -Is)"
done
echo "gzip finished $(date -Is)"
ls -lh
