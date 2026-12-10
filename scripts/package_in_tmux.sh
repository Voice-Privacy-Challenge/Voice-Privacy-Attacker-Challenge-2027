#!/bin/bash
cd /app/raid/vpc/Voice-Privacy-Attacker-Challenge-2027
echo "packing started $(date -Is)"
python3 -u scripts/pack_systems.py
echo "packing finished $(date -Is)"
