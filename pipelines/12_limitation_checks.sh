#!/usr/bin/env bash
# Limitation checks. Results: results/checks/other_llm_families.txt and memorisation_and_dated_evidence.txt.
# Llama and Gemma are gated on Hugging Face: accept their licences and run `huggingface-cli login` first. Needs ddgs.
set -euo pipefail
K=scripts/knowledge_experts; E=scripts/evidence
# second LLM families, same prompts as the Qwen experts
LLM2_MID=microsoft/phi-4 LLM2_TAG=phi4 python $K/score_llm_family.py
LLM2_MID=meta-llama/Llama-3.1-8B-Instruct LLM2_TAG=llama31_8b python $K/score_llm_family.py
LLM2_MID=google/gemma-2-9b-it LLM2_TAG=gemma2_9b LLM2_CDT=float32 python $K/score_llm_family.py
# memorisation (Snopes 2020-22 vs 2025+), time-filtered evidence, evidence for all MediaEval + 1000 Fakeddit posts
python $E/ev_time_retrieve.py
EV2_MID=Qwen/Qwen2.5-14B-Instruct EV2_TAG=qwen14b python $E/ev_time_llm.py
EV2_MID=microsoft/phi-4 EV2_TAG=phi4 python $E/ev_time_llm.py
EV2_MID=meta-llama/Llama-3.1-8B-Instruct EV2_TAG=llama31_8b python $E/ev_time_llm.py
# dated evidence used in the paper (Google News + Wikipedia revisions before the fact-check date): retr3.py, ev3_llm.py, t2_summary.py
python $E/ev_time_summary.py                       # -> results/lim_summary.txt
# image caption + OCR text given to the LLM verifier (needs captions / OCR of 08 and evidence of 09)
for d in me snopes; do
  python $E/ev_capocr_llm.py 14b $d none,capocr,all_clean_capocr,allrev_capocr
  CUDA_VISIBLE_DEVICES=0 python $E/ev_capocr_llm.py vl7b $d capocr,all_clean_capocr
done
