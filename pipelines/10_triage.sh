#!/usr/bin/env bash
# TRIAGE: calibrated soft router between the pattern expert and the (evidence-grounded) knowledge expert.
# CPU only; reads the saved per-post probabilities and LLM scores from 02, 03, 08 and 09.
set -euo pipefail
python scripts/triage/triage.py
