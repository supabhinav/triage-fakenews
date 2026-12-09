#!/usr/bin/env bash
# Robustness, explainability, calibration, rationale distillation and cost. Needs the checkpoints in ckpt/ from 02.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 python scripts/robustness/robustness.py
CUDA_VISIBLE_DEVICES=0 python scripts/robustness/robustness_qvl.py 0 & CUDA_VISIBLE_DEVICES=1 python scripts/robustness/robustness_qvl.py 1 & wait
python scripts/robustness/robustness_analysis.py
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/xai.py
python scripts/analysis/calibration.py
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/rationale_gen.py
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/rationale_distill.py 0 1
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/efficiency_bench.py
