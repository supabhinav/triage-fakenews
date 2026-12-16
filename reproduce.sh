#!/usr/bin/env bash
# One entry point for the paper runs. Usage: bash reproduce.sh [check|main|all|tables]
# Outputs go to $FND_WORK (default ./work); raw downloads and images to $FND_RAW (default $FND_WORK/raw).
set -euo pipefail
cd "$(dirname "$0")"
export FND_WORK=${FND_WORK:-$PWD/work}
export FND_RAW=${FND_RAW:-$FND_WORK/raw}
mkdir -p "$FND_WORK" "$FND_RAW"
run() { echo; echo "==== $1 ($(date -u +%H:%M) UTC)"; bash "pipelines/$1"; }
case "${1:-check}" in
  check)
    run 00_data.sh
    python scripts/pattern_experts/frozen_fusion.py --no-qwen     # expect all + mlp acc 0.858 +- 0.003, AUC 0.931
    ;;
  main)
    for p in 00_data.sh 01_baseline.sh 02_pattern_experts.sh 03_knowledge_experts.sh 04_stacking.sh; do run $p; done
    ;;
  all)
    for p in pipelines/[0-9][0-9]_*.sh; do run "$(basename "$p")"; done
    ;;
  tables)   # CPU only, needs the per-post predictions in $FND_WORK/results
    run 04_stacking.sh
    python scripts/scaling/scale_analysis.py
    python scripts/robustness/robustness_analysis.py
    python scripts/cross_domain/mediaeval_analysis.py
    python scripts/extensions/ext_analysis.py
    python scripts/extensions/round2_analysis.py
    python scripts/evidence/ev_analysis.py
    python scripts/evidence/rev_analysis.py
    python scripts/triage/triage.py
    ;;
  *) echo "usage: bash reproduce.sh [check|main|all|tables]"; exit 1 ;;
esac
echo "done: results in $FND_WORK/results"
