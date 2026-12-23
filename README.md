# TRIAGE: Trust-aware Routing between Image-text pattern experts And Grounded-Evidence fact-checkers for Multimodal Fake News Detection

Code for the paper *"TRIAGE: Trust-aware Routing between Image-text pattern experts And Grounded-Evidence fact-checkers for Multimodal Fake News Detection"* (Abhinav Jha and Ujwala Baruah, NIT Silchar; under review).

The work starts from a reproduction of Setiawan et al., *An image and text-based fake news detection with transfer
learning*, PLoS ONE 20(6): e0324394, 2025 (CLIP + LoRA on a 4k-post Fakeddit subset, Snopes transfer test). It then
asks which signal transfers across domains:

- **Pattern experts** trained on Fakeddit: frozen CLIP/SigLIP fusion, CLIP-L and SigLIP with LoRA, DeBERTa-v3, and
  Qwen2.5-VL-3B/7B fine-tuned with LoRA, combined in a late-fusion stack.
- **Knowledge experts** used zero-shot: Qwen2.5-VL-3B/7B and Qwen2.5-7B/14B/32B fact-checker prompts, optionally with
  retrieved evidence.
- **TRIAGE** calibrates both experts and routes each post between them with a gate that uses only label-free signals
  (out-of-distribution scores, confidence, expert disagreement). It is evaluated leave-one-domain-out on Fakeddit,
  Snopes and MediaEval 2016.

## Main results

All numbers are on the base paper's fixed 4,210-post Fakeddit test set (fake-class P/R/F1, threshold 0.5) or zero-shot on
the transfer sets. Means over seeds; full tables in `results/`.

| System | Train posts | Acc | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Base paper, CLIP+LoRA r16 (reported) | 4k | 0.833 | 0.881 | - | 0.794 | - |
| CLIP+LoRA r16 (our reproduction, 5 seeds) | 4k | 0.838 | - | - | 0.810 | 0.908 |
| Late-fusion stack (CLIP-L LoRA, SigLIP LoRA, frozen fusion, DeBERTa, Qwen-3B) | 4k | 0.884 | 0.890 | 0.841 | 0.865 | 0.952 |
| Stack + Qwen2.5-VL-3B LoRA | 4k | 0.898 | - | - | 0.882 | - |
| **Stack + Qwen2.5-VL-3B LoRA (3 seeds)** | 20k | **0.906** | **0.914** | **0.870** | **0.891** | **0.966** |

Cross-domain (AUC; Fakeddit-trained pattern experts vs zero-shot knowledge experts):

| | Snopes (412) | MediaEval 2016 EN (627) |
|---|---|---|
| Best Fakeddit-trained model | 0.54-0.68 | 0.69 |
| Qwen2.5-32B fact-checker, zero-shot | 0.793 | near chance |
| LLM ensemble + filtered web and reverse-image evidence | **0.842** | no gain |

**TRIAGE** (leave-one-domain-out): mean AUC over the three datasets rises from 0.753 to **0.812** and Snopes AUC from
0.617 to **0.832**, while Fakeddit AUC stays at 0.940.

With Snopes labels (5-fold cross-validation, so not zero-shot), averaging a Qwen2.5-7B text LoRA with the evidence ensemble
gives Snopes AUC **0.891** against 0.835 for the ensemble alone (p < .001). Adding the Qwen2.5-VL LoRA to TRIAGE's pattern
expert gains 0.010-0.019 AUC on Fakeddit; its Snopes and MediaEval changes are not significant.

Also reported: Snopes accuracy in the base paper (0.714) equals the majority-class rate (0.709); unfiltered web evidence
leaks Snopes labels; negated prompts invert VLM judgements (yes-bias). See `results/writeups/` for every experiment.

## Reproduce

```bash
git clone https://github.com/supabhinav/triage-fakenews && cd triage-fakenews
pip install -r requirements.txt                 # add requirements-extras.txt for OCR, evidence retrieval, distillation
bash reproduce.sh check                         # ~15 min on one T4: data + frozen fusion sanity check (acc 0.858, AUC 0.931)
bash reproduce.sh main                          # data -> baseline -> pattern + knowledge experts -> stacks (paper main tables)
bash reproduce.sh all                           # every pipeline 00-12 (scaling, robustness, MediaEval, extensions, evidence, TRIAGE, adaptation, limitation checks)
bash reproduce.sh tables                        # CPU only: rebuild the tables from saved predictions in $FND_WORK/results
```

`reproduce.sh` runs the numbered scripts in `pipelines/` in order; each can also be run alone. The paper runs used Kaggle
"GPU T4 x2" sessions.

## Layout

```
fnd/                 shared helpers: paths, label mappings, prompts, metrics, significance tests
scripts/
  data/              download + clean Fakeddit subset, Snopes, MediaEval 2016, the 20k Fakeddit pool
  baseline/          frozen CLIP/ALIGN probes (base-paper reproduction)
  pattern_experts/   frozen fusion heads, LoRA encoders (CLIP-B/32, CLIP-L/14-336, SigLIP), DeBERTa, Qwen2.5-VL LoRA
  knowledge_experts/ zero-shot LLM/VLM fact-checker scoring, Snopes text LoRA
  stacking/          late-fusion stacks, F1/precision tables, ablation + significance, disagreement-aware stacking
  scaling/           training-set-size curve (1k to 20k posts)
  robustness/        image/text perturbations
  analysis/          explainability, calibration, rationale distillation, cost benchmark
  cross_domain/      MediaEval analysis, mixed-domain fine-tuning, few-shot adaptation and calibration (xdom_*)
  extensions/        consistency features, OCR, captions, gated fusion, noisy-label check
  evidence/          Wikipedia / web / reverse-image evidence retrieval with leakage filters, evidence-augmented verifiers
  triage/            the TRIAGE router and its ablations (CPU only)
pipelines/           00_data.sh ... 12_limitation_checks.sh: run order (12 has no results yet)
notebooks/           week-3 core pipeline and week-4 knowledge-expert notebooks (same steps, notebook form)
configs/hparams.yaml all seeds and hyperparameters in one place (reference record)
results/             result tables and write-ups from the paper runs (see "Results files" below)
data/                label mapping, split / id files (no posts or images)
env/                 environment file and exact versions of the paper runs
```

## Setup

```bash
git clone https://github.com/supabhinav/triage-fakenews && cd triage-fakenews
pip install -r requirements.txt            # + requirements-extras.txt for OCR, evidence retrieval, distillation
export FND_WORK=$PWD/work                  # all tables, features, predictions and checkpoints go here
export FND_RAW=$FND_WORK/raw               # downloaded archives and images (several GB)
bash pipelines/00_data.sh                  # builds data/fakeddit_clean.csv, snopes_clean.csv, mediaeval_clean.csv, splits.json
```

Run every command from the repository root. All runs in the paper used free cloud GPUs (Kaggle "GPU T4 x2", 2 x 16 GB,
fp16; the first week on a Colab T4). Most scripts are resumable: they skip outputs that already exist.

## Paper tables and figures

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
| Limitation checks (not finished) | other LLM families, memorisation, time-filtered evidence, caption + OCR input | `pipelines/12_limitation_checks.sh` |
| Fig: negated prompts | yes-bias / negation inversion | `scripts/knowledge_experts/score_llm.py vl3b (or vl7b) snopes claim_false,claim_false_text,...` + `compute_all_f1.py` |
| Table + Fig: robustness | 9 perturbations | `pipelines/06_robustness_analysis.sh` -> `scripts/robustness/robustness_analysis.py` |
| Table + Fig: calibration | ECE in and out of domain, temperature scaling | `scripts/analysis/calibration.py` |
| Explainability | Grad-CAM, token attribution, modality Shapley, deletion test | `scripts/analysis/xai.py` |
| Rationale distillation | LLM-rationale auxiliary loss for CLIP-L | `scripts/analysis/rationale_gen.py`, `rationale_distill.py` |
| Table: cost | parameters, latency, memory on one T4 | `scripts/analysis/efficiency_bench.py` |

Quick check that the setup is right: `python scripts/pattern_experts/frozen_fusion.py --no-qwen` should print
`all + mlp` accuracy 0.858 +- 0.003 and AUC 0.931 on the Fakeddit test set (about 15 minutes on one T4).

## Conventions

- Label 1 = fake in every dataset; precision, recall and F1 are for the fake class; threshold 0.5 unless stated.
- Test set = the base paper's 4,210-post Fakeddit validation file, never used for training, early stopping or stacking.
  Stackers and thresholds are fitted on each seed's 400 validation posts.
- Per-post predictions are saved as `results/probs_{,val_,snopes_,me_}<model>_s<seed>.npy` (order = `splits.json`
  test ids, `snopes_clean.csv`, `mediaeval_clean.csv`); LLM scores as `results/<model>_<dataset>_<prompt>.csv`.
- Snopes is 70.9% fake, so accuracy there is compared with the 0.709 majority rate; we report AUC and macro-F1.

## Released artifacts

The datasets are not redistributed (see `data/README.md`). `results/scores/` holds per-post scores (ids, labels and
probabilities only, no post text): every LLM / evidence-LLM run on the three datasets (`llm/`), the trained pattern models on
Snopes and MediaEval (`pattern_probs_*.csv`), and the two zero-shot experts on Snopes (`snopes_zero_shot_logits.csv`).
`python scripts/unpack_scores.py` puts them where the analysis scripts expect them.

The following will be attached to the GitHub release and archived on Zenodo:

- per-post predictions of the trained models on the Fakeddit test and validation posts (`results/*.npy`)
- LoRA adapters + classification heads (`ckpt/`) for CLIP-B/32, CLIP-L, SigLIP, Qwen2.5-VL-3B/7B
- split and id files (`data/splits/`), including the 20k Fakeddit pool ids
- the filtered evidence sets used for the evidence experiments

## Results files

`results/` holds the numbers behind the paper, as produced on Kaggle (no checkpoints):

- `results/all_results_f1.md`, `results/all_results_f1.csv`: accuracy, fake-class P/R/F1, macro-F1 and AUC for every run (4k regime).
- `results/tables/`: raw tables written by the analysis scripts (scaling, robustness, calibration, efficiency, MediaEval,
  evidence and reverse-image evidence, leak diagnostics, QVL-LoRA 4k/20k stacks, round-2 and px512 tables, extensions,
  fusion heads, disagreement stacking, TRIAGE tables, event-disjoint check, Snopes text LoRA, cross-dataset adaptation
  `xdom_*`, text-LoRA fusion, TRIAGE + QVL-LoRA).
- `results/scores/`: per-post scores (see "Released artifacts").
- `results/writeups/`: one write-up per experiment round, in run order (`week3_*` ... `week5_*`, `dec5_results.md`,
  `extensions_results.md`, `evidence_retrieval_results.md`, `qwenvl_lora_results.md`, `mediaeval_results.md`,
  `round_dec8_results.md` (final 20k stack + QVL-LoRA, 3 seeds: acc .906, F1 .891, AUC .966),
  `reverse_image_evidence_results.md`, `cross_dataset_results.md` (Dec 16-20)). File paths inside them refer to the original Kaggle working copies;
  the cleaned script of the same name lives under `scripts/`. Kaggle accounts are anonymised as "account A-D".

## Known differences from the paper runs

- The paper runs were driven from Kaggle notebooks; this repository contains the same scripts with paths made
  configurable and the notebook-only glue (session restore, job queues) removed. The pipelines give the run order.
- Web-search evidence and the 20k Fakeddit image pool depend on what was online in December 2026; use the released
  evidence sets and id lists for an exact rerun.
- fp16 inference on T4 GPUs is not bit-exact across hardware; expect differences in the third decimal.

## Citation

See `CITATION.cff`. Please also cite the base paper (Setiawan et al., PLoS ONE 2025) and the dataset papers
(Fakeddit, Nakamura et al. 2020; MediaEval 2016 Verifying Multimedia Use, Boididou et al.).

## License

Code: MIT (see `LICENSE`). Datasets keep their original licenses and terms of use.
