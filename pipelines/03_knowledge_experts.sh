#!/usr/bin/env bash
# Zero-shot LLM / VLM fact-checkers (knowledge experts) on all three datasets, plus the Snopes-tuned text LoRA.
set -euo pipefail
K=scripts/knowledge_experts
python $K/score_llm.py vl3b snopes claim_false,claim_false_text,factcheck,img_support      # negation / yes-bias probes
python $K/score_llm.py vl7b snopes post_fake,claim_true,claim_text,claim_false,claim_false_text,factcheck,img_support
python $K/score_llm.py vl7b fakeddit,me claim_text,claim_true
python $K/score_llm.py llm7b snopes,fakeddit claim,fact
python $K/score_llm.py llm14b snopes,fakeddit,me claim,fact
python $K/score_llm.py llm32b snopes claim,fact
python $K/score_llm.py llm32b fakeddit,me fact
CUDA_VISIBLE_DEVICES=0,1 python $K/snopes_text_lora.py           # Qwen2.5-7B text LoRA, 5-fold CV on Snopes
