#!/usr/bin/env bash
# Consistency features, OCR, VLM captions, gated fusion, DeBERTa on caption/OCR text, noisy-label check.
set -euo pipefail
X=scripts/extensions
CUDA_VISIBLE_DEVICES=0 python $X/ext_caption.py 0 1 & CUDA_VISIBLE_DEVICES=1 python $X/ext_ocr.py 0 1 & wait
python $X/ext_feats.py
python $X/ext_fusion.py
CUDA_VISIBLE_DEVICES=0 python $X/ext_deberta.py capocr 0 1 2 3 4
CUDA_VISIBLE_DEVICES=0 python $X/ext_deberta.py cap 0 1 2 & CUDA_VISIBLE_DEVICES=1 python $X/ext_deberta.py ocr 0 1 2 & wait
python $X/ext_analysis.py
python $X/qvl_analysis.py
# noisy-label check: 2-fold cross-fit QVL-3B on each seed's train halves, flag, retrain on the cleaned set
python $X/noise_prep.py
P=scripts/pattern_experts/qvl_lora.py; W=${FND_WORK:-work}
for s in 0 1; do
  QVL_TAG=qvl3b_noiseA_lora QVL_TRIDS=$W/data/noise_halfA.json QVL_XSC=$W/data/noise_halfB.json QVL_XSONLY=1 CUDA_VISIBLE_DEVICES=0 python $P $s & \
  QVL_TAG=qvl3b_noiseB_lora QVL_TRIDS=$W/data/noise_halfB.json QVL_XSC=$W/data/noise_halfA.json QVL_XSONLY=1 CUDA_VISIBLE_DEVICES=1 python $P $s & wait
done
python $X/noise_flag.py
QVL_TAG=qvl3b_clean_lora QVL_TRIDS=$W/data/noise_clean.json CUDA_VISIBLE_DEVICES=0 python $P 0 & \
QVL_TAG=qvl3b_clean_lora QVL_TRIDS=$W/data/noise_clean.json CUDA_VISIBLE_DEVICES=1 python $P 1 & wait
python $X/round2_analysis.py
