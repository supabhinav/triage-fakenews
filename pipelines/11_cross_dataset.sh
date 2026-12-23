#!/usr/bin/env bash
# Cross-dataset adaptation (Dec 16-19): few-shot, router tuning, calibration, Snopes text LoRA fusion, TRIAGE + QVL-LoRA.
# Needs the per-post scores of 02, 03, 07, 09 (or `python scripts/unpack_scores.py` for the Snopes / MediaEval ones).
set -euo pipefail
X=scripts/cross_domain; K=scripts/knowledge_experts
# CPU: k-shot target adaptation, 50 repeated splits (MediaEval splits are event-disjoint)
python $X/xdom_llm.py            # LLM / evidence scores only
python $X/xdom_combo.py          # pattern + knowledge experts: tuned gate / router, stacked LR, embedding head (needs features/)
python $X/xdom_smooth.py         # label-free same-image averaging on MediaEval
python $X/xdom_mixed.py          # mixed-source QVL-LoRA (xdev runs of 07) on held-out posts, fused with the zero-shot experts
python $X/xdom_calib.py          # temperature / Platt / bias / isotonic calibration and deployment threshold
# GPU: Snopes text LoRA, out-of-fold (5 folds x 5 seeds), then fusion with the zero-shot evidence ensemble
python $K/snopes_text_lora_cv5.py
python $K/fuse_text_lora.py
# CPU: TRIAGE with the Qwen2.5-VL-3B LoRA added to the pattern expert, bootstrap vs the original run (10_triage.sh)
TRUST_OUT=trust_qvl PAT=fusionme_all_mlp,siglipme_lora,clipLme_lora,b32me_lora,Q3,ext_imgonly,ext_textonly,qvl3b_lora python scripts/triage/triage.py
python scripts/triage/triage_qvl_boot.py
