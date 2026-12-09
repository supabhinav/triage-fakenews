#!/usr/bin/env bash
# Training-set-size curve (1k, 2k, 3.6k, 10k, 20k). Needs scripts/data/prepare_fakeddit20k.py. Two T4s.
set -euo pipefail
S=scripts/scaling
python $S/scale_fusion.py
CUDA_VISIBLE_DEVICES=0 python $S/scale_lora.py clipL 20000 0 & CUDA_VISIBLE_DEVICES=1 python $S/scale_lora.py clipL 20000 1 & wait
CUDA_VISIBLE_DEVICES=0 python $S/scale_lora.py clipL 10000 0 & CUDA_VISIBLE_DEVICES=1 python $S/scale_lora.py clipL 10000 1 & wait
CUDA_VISIBLE_DEVICES=0 bash -c "python $S/scale_lora.py clipL 1000 0 1 && python $S/scale_lora.py clipL 2000 0 1" & \
CUDA_VISIBLE_DEVICES=1 bash -c "python $S/scale_lora.py b32 1000 0 1 2 && python $S/scale_lora.py b32 2000 0 1 2" & wait
CUDA_VISIBLE_DEVICES=0 python $S/scale_lora.py b32 10000 0 1 2 & CUDA_VISIBLE_DEVICES=1 python $S/scale_lora.py b32 20000 0 1 2 & wait
CUDA_VISIBLE_DEVICES=0 bash -c "python $S/scale_deberta.py 20000 0 1 && python $S/scale_deberta.py 10000 0 1" & \
CUDA_VISIBLE_DEVICES=1 bash -c "python $S/scale_deberta.py 3600 0 1 && python $S/scale_deberta.py 1000 0 1 && python $S/scale_deberta.py 2000 0 1" & wait
python $S/scale_analysis.py
