#!/usr/bin/env bash
# Pattern experts trained on Fakeddit (4k regime, seeds 0-4). Two T4s: one process per GPU.
set -euo pipefail
S=scripts/pattern_experts
python $S/fusion_heads.py                                    # frozen 'concat'/'all' heads scored on Fakeddit/Snopes/MediaEval (fusionme_*)
CUDA_VISIBLE_DEVICES=0 python $S/lora_encoders.py siglip 0 1 2 3 4 & \
CUDA_VISIBLE_DEVICES=1 python $S/lora_encoders.py clipL 0 1 2 3 4 & wait
CUDA_VISIBLE_DEVICES=0 python $S/deberta_text.py 0 1 2 3 4 & \
CUDA_VISIBLE_DEVICES=1 python $S/clipL_lora.py 0 1 2 3 4 & wait     # first CLIP-L / SigLIP runs (week-5 tags clipL_lora, siglip_lora)
CUDA_VISIBLE_DEVICES=0 python $S/siglip_lora.py 0 1 2 3 4 & \
CUDA_VISIBLE_DEVICES=1 python $S/siglip_lora_v2.py 0 1 2 3 4 & wait
CUDA_VISIBLE_DEVICES=0 python $S/clipL_lora_v2.py 0 1 2 3 4
# Qwen2.5-VL-3B + LoRA (Yes/No classifier), 4k regime, seeds 0-3, one GPU each
export QVL_MID=Qwen/Qwen2.5-VL-3B-Instruct QVL_TAG=qvl3b_lora QVL_EP=2
CUDA_VISIBLE_DEVICES=0 python $S/qvl_lora.py 0 2 & CUDA_VISIBLE_DEVICES=1 python $S/qvl_lora.py 1 3 & wait
# Qwen2.5-VL-7B + LoRA, split over both GPUs (4k s0; 10k subset of the 20k pool s0, s1 -> needs prepare_fakeddit20k.py)
QVL_MID=Qwen/Qwen2.5-VL-7B-Instruct QVL_TAG=qvl7b_lora QVL_DMAP=auto CUDA_VISIBLE_DEVICES=0,1 MAX_MIN=200 python $S/qvl_lora.py 0
for s in 0 1; do QVL_MID=Qwen/Qwen2.5-VL-7B-Instruct QVL_TAG=qvl7b_lora QVL_DMAP=auto CUDA_VISIBLE_DEVICES=0,1 \
  QVL_N=10000 QVL_EP=1 QVL_EVAL=1250 MAX_MIN=280 python $S/qvl_lora.py $s; done
# Qwen2.5-VL-3B + LoRA on 20k posts (256 px, and 512 px), seeds 0|1
QVL_N=20000 QVL_EP=1 QVL_EVAL=2500 MAX_MIN=270 CUDA_VISIBLE_DEVICES=0 python $S/qvl_lora.py 0 & \
QVL_N=20000 QVL_EP=1 QVL_EVAL=2500 MAX_MIN=270 CUDA_VISIBLE_DEVICES=1 python $S/qvl_lora.py 1 & wait
QVL_TAG=qvl3b_px512_lora QVL_MAXPIX=512 QVL_N=20000 QVL_EP=1 QVL_EVAL=2500 MAX_MIN=270 CUDA_VISIBLE_DEVICES=0 python $S/qvl_lora.py 0 & \
QVL_TAG=qvl3b_px512_lora QVL_MAXPIX=512 QVL_N=20000 QVL_EP=1 QVL_EVAL=2500 MAX_MIN=270 CUDA_VISIBLE_DEVICES=1 python $S/qvl_lora.py 1 & wait
# test-time resolution ablation (trained at 256 px, scored at 512 px)
QVL_MAXPIX=512 CUDA_VISIBLE_DEVICES=0 python $S/qvl_rescore.py sc20000_qvl3b_lora_s0 qvl3b_lora_s0
