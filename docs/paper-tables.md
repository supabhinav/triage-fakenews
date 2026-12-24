# Paper tables and figures

Each row gives the pipeline stage that produces the inputs and the script that prints the table. Outputs land in
`$FND_WORK/results/`. Trained models use seeds 0-4 unless the table says otherwise.

| Paper item | What | Run |
|---|---|---|
| Table: datasets | dataset sizes, fake share | `pipelines/00_data.sh` (prints the counts) |
| Table: hyperparameters | training settings | `configs/hparams.yaml` |
| Table: reproduction of the base paper | frozen CLIP text/image/concat, ALIGN, CLIP+LoRA r=4/8/16, literal "50 iterations" | `pipelines/01_baseline.sh` -> `scripts/baseline/frozen_probes.py`, `scripts/pattern_experts/lora_encoders.py b32`, then `scripts/stacking/compute_all_f1.py` |
| Table: main Fakeddit results; Fig: comparison bars | single models and stacks, 4k and 20k | `pipelines/01`-`04`; table from `scripts/stacking/compute_all_f1.py`, `stack_siglip_lora.py`, `scripts/extensions/round2_analysis.py` (QVL-LoRA stacks) |
| Significance vs reproduced baseline; Fig: confusion matrix | paired bootstrap, McNemar, confusion of FULL stack | `scripts/stacking/ablation_significance.py` |
| Fig: training-set size | scaling curve | `pipelines/05_scaling.sh` -> `scripts/scaling/scale_analysis.py` |
| Table: leave-one-input-out ablation | which stack inputs matter | `scripts/stacking/ablation_significance.py` |
| Table: extensions | consistency features, OCR, captions, ICG gated head, DeBERTa on caption/OCR | `pipelines/08_extensions.sh` -> `scripts/extensions/ext_analysis.py` |
| Disagreement-aware stacking | DA-feat / DA-int / DA-gate | `scripts/stacking/disagreement_stack.py` |
| Noisy-label check | cross-fitted flagging + retrain | `pipelines/08_extensions.sh` (noise_* + `round2_analysis.py`) |
| Table: Snopes; Fig: which signal transfers | zero-shot transfer, majority baseline, LLM fact-checkers | `pipelines/03_knowledge_experts.sh` + `scripts/stacking/compute_all_f1.py`; Snopes text LoRA: `scripts/knowledge_experts/snopes_text_lora.py` |
| Fig: scaling the LLM fact-checker | 3B -> 32B AUC on three datasets | `pipelines/03_knowledge_experts.sh` (scores) + `compute_all_f1.py`, `mediaeval_analysis.py` |
| Table: MediaEval 2016 | zero-shot transfer, event-cluster CIs | `pipelines/07_cross_domain.sh` -> `scripts/cross_domain/mediaeval_analysis.py` |
| Mixed-domain fine-tuning | QVL-LoRA + 100 Snopes + 100 MediaEval posts | `pipelines/07_cross_domain.sh` -> `mixed_domain_analysis.py` |
| Table: evidence | AUC with Wikipedia / web / caption evidence, leakage controls | `pipelines/09_evidence.sh` -> `scripts/evidence/ev_analysis.py` |
| Table: reverse-image evidence | Yandex reverse image search pages as evidence (revimg, all + revimg), source-post leak filter | `pipelines/09_evidence.sh` (second half) -> `scripts/evidence/rev_retrieve.py`, `rev_build.py`, `rev_analysis.py` |
| Event-disjoint mixed-domain check | xd100 gain on unseen images / unseen MediaEval events (xdev runs) | `pipelines/07_cross_domain.sh` -> `scripts/cross_domain/xd_disjoint.py` |
| Fusion-head baselines | cross-attention and bilinear (MFB) heads, alone and in the stack | `pipelines/08_extensions.sh` -> `scripts/extensions/ext_fusion.py xattn ...`, `fusion_heads_analysis.py` |
| 512 px QVL ablation | QVL-3B LoRA trained at 512 px on 20k posts | `pipelines/02_pattern_experts.sh` (px512 runs) -> `scripts/extensions/px512_stack.py` |
| Table + Fig: TRIAGE (LODO); Table: TRIAGE ablation; Fig: selective prediction | router results, ablations, deferral curve | `pipelines/10_triage.sh` -> `scripts/triage/triage.py` |
| Few-shot target adaptation, router tuning, calibration | k = 20-200 target labels, event-disjoint MediaEval splits | `pipelines/11_cross_dataset.sh` -> `scripts/cross_domain/xdom_*.py` |
| Snopes text LoRA + evidence ensemble | out-of-fold fusion, paired bootstrap | `pipelines/11_cross_dataset.sh` -> `snopes_text_lora_cv5.py`, `fuse_text_lora.py` |
| TRIAGE + QVL-LoRA | pattern expert with Qwen2.5-VL LoRA, bootstrap vs original | `pipelines/11_cross_dataset.sh` -> `triage.py`, `triage_qvl_boot.py` |
| Other LLM families, memorisation, dated evidence | Phi-4, Llama-3.1-8B, Gemma-2-9B; Snopes 2020-22 vs 2025+; evidence dated before the fact-check | `pipelines/12_limitation_checks.sh`, `scripts/evidence/retr3.py`, `ev3_llm.py`, `t2_summary.py`, `scripts/checks/llm2_sig.py` |
| Router audit (original vs independent views) | label-free routing table and reliability estimates | `scripts/checks/triage_audit.py` |
| Evidence significance (two-sided, Holm) | evidence table p values | `scripts/checks/evidence_stats.py` |
| Unused Fakeddit posts | finished models on 3,000 unused posts | `scripts/checks/fresh_fakeddit/go_fresh.sh` |
| Table: FineFake | frozen system on three FineFake groups | `scripts/checks/finefake/go_finefake.sh` |
| MIMoE-FND | trained on the 4k split | `scripts/checks/mimoe_fnd/go_mimoe.sh` |
| Fig: negated prompts | yes-bias / negation inversion | `scripts/knowledge_experts/score_llm.py vl3b (or vl7b) snopes claim_false,claim_false_text,...` + `compute_all_f1.py` |
| Table + Fig: robustness | 9 perturbations | `pipelines/06_robustness_analysis.sh` -> `scripts/robustness/robustness_analysis.py` |
| Table + Fig: calibration | ECE in and out of domain, temperature scaling | `scripts/analysis/calibration.py` |
| Explainability | Grad-CAM, token attribution, modality Shapley, deletion test | `scripts/analysis/xai.py` |
| Rationale distillation | LLM-rationale auxiliary loss for CLIP-L | `scripts/analysis/rationale_gen.py`, `rationale_distill.py` |
| Table: cost | parameters, latency, memory on one T4 | `scripts/analysis/efficiency_bench.py` |

All paths are relative to the repository root. Back to the [main README](../README.md).
