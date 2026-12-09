#!/usr/bin/env bash
# Base-paper reproduction (Table "repro") and the frozen-encoder fusion heads. One T4 is enough.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
python scripts/knowledge_experts/score_llm.py vl3b fakeddit,snopes,me post_fake,claim_true,claim_text   # zero-shot Qwen2.5-VL-3B
python scripts/pattern_experts/frozen_fusion.py          # CLIP/SigLIP features, concat/all heads, late fusion with Qwen-3B
python scripts/baseline/frozen_probes.py                 # frozen CLIP B/32 text/image/concat + ALIGN probes
python scripts/pattern_experts/lora_encoders.py b32 0 1 2 3 4               # CLIP B/32 + LoRA r16 (paper recipe)
for r in 4 8; do LORA_R=$r python scripts/pattern_experts/lora_encoders.py b32 0 1 2 3 4; done   # rank 4 / 8 variants (tags b32me_lora_r4, _r8)
