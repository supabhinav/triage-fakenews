# Which signal transfers? Image-text models, language-model fact-checkers and the limits of label-free routing in multimodal fake news detection

**In short:** image-text models trained on one source of fake posts work well there and poorly elsewhere, while zero-shot
language-model fact-checkers show the opposite pattern on fact-checked claims. We test whether the right one can be picked
without labels. Our router, TRIAGE, seemed to do this on Snopes, but only because one model score was used twice: inside an
expert and in the check of that expert. With independent views the gain disappears.

Code for the paper *"Which signal transfers? Image-text models, language-model fact-checkers and the limits of label-free routing in multimodal fake news detection"* (Abhinav Jha and Ujwala Baruah, NIT Silchar; manuscript in preparation).

The work starts from a reproduction of Setiawan et al., *An image and text-based fake news detection with transfer
learning*, PLoS ONE 20(6): e0324394, 2025 (CLIP + LoRA on a 4k-post Fakeddit subset, Snopes transfer test). It then
asks which signal transfers across domains:

- **Pattern experts** trained on Fakeddit: frozen CLIP/SigLIP fusion, CLIP-L and SigLIP with LoRA, DeBERTa-v3, and
  Qwen2.5-VL-3B/7B fine-tuned with LoRA, combined in a late-fusion stack.
- **Knowledge experts** used zero-shot: Qwen2.5-VL-3B/7B and Qwen2.5-7B/14B/32B fact-checker prompts, optionally with
  retrieved evidence.
- **TRIAGE** calibrates both experts and routes each post between them with a gate that uses only label-free signals.
  It is evaluated leave-one-domain-out on Fakeddit, Snopes and MediaEval 2016, and then checked with independent views.

## Main results

All numbers are on the base paper's fixed 4,210-post Fakeddit test set (fake-class P/R/F1, threshold 0.5) or zero-shot on
the transfer sets. Means over seeds; full tables in `results/`.

| System | Train posts | Acc | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Base paper, CLIP+LoRA r16 (reported) | 4k | 0.833 | 0.875 | 0.727 | 0.794 | - |
| CLIP+LoRA r16 (our reproduction, 5 seeds) | 4k | 0.838 | 0.842 | 0.782 | 0.810 | 0.908 |
| Late-fusion stack (CLIP-L LoRA, SigLIP LoRA, frozen fusion, DeBERTa, Qwen-3B) | 4k | 0.884 | 0.890 | 0.841 | 0.865 | 0.952 |
| Stack + Qwen2.5-VL-3B LoRA | 4k | 0.898 | - | - | 0.882 | - |
| **Stack + Qwen2.5-VL-3B LoRA (3 seeds)** | 20k | **0.906** | **0.914** | **0.870** | **0.891** | **0.966** |

Cross-domain (AUC; Fakeddit-trained pattern experts vs zero-shot knowledge experts):

| | Snopes (412) | MediaEval 2016 EN (627) |
|---|---|---|
| Best Fakeddit-trained model | 0.54-0.68 | 0.71 |
| Qwen2.5-32B fact-checker, zero-shot | 0.793 | near chance |
| LLM ensemble + filtered but undated web and reverse-image evidence (upper bound) | 0.842 | no gain |

**TRIAGE** (label-free routing, leave-one-domain-out, with evidence). Snopes AUC of the unsupervised router TRIAGE-U:

| Setup | TRIAGE-U |
|---|---|
| Original (one model score shared by the pattern expert and the reliability check) | 0.835 |
| Independent views | 0.569 |

Earlier versions of this page reported the original setup as a gain. It does not hold: with independent views the router is
worse than a plain average of the two experts.

**Checks added in December 2026.** The gains of the stacks hold on 3,000 Fakeddit posts that were not used before (4k stack
over CLIP+LoRA: +0.039 accuracy; 20k stack + QVL-LoRA over 20k CLIP+LoRA: +0.026). MIMoE-FND, retrained on the 4k split with its public code,
reaches 0.765 accuracy and 0.706 F1.

FineFake played no part in the design and nothing was trained or tuned on it (1,000 posts per group, no web evidence, AUC):

| Group | Pattern expert | Knowledge expert (LLMs) | Plain average | TRIAGE-U |
|---|---|---|---|---|
| Snopes | 0.458 | **0.682** | 0.515 | 0.503 |
| Social media | 0.397 | **0.610** | 0.434 | 0.445 |
| News outlets | 0.505 | 0.560 | 0.524 | 0.561 |

The LLM fact-checkers lead on two of the three groups. The router fails the rule fixed in advance: it beats the plain average in
only one group and is significantly worse on Snopes.

With Snopes labels (5-fold cross-validation, so not zero-shot), averaging a Qwen2.5-7B text LoRA with the evidence ensemble
gives Snopes AUC **0.891** against 0.835 for the ensemble alone (p < .001). Adding the Qwen2.5-VL LoRA to TRIAGE's pattern
expert raises Fakeddit AUC by about 0.010; its Snopes and MediaEval changes are not significant.

Also reported: Snopes accuracy in the base paper (0.714) is close to the majority-class rate (0.709); unfiltered web evidence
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
  checks/            December 2026 checks: router audit, evidence statistics, unused Fakeddit posts, MIMoE-FND, FineFake
pipelines/           00_data.sh ... 12_limitation_checks.sh: run order (12: other LLM families, memorisation, dated evidence)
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

[docs/paper-tables.md](docs/paper-tables.md) maps every table and figure in the paper to the pipeline and script that
produce it.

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

Not in the repository: per-post predictions of the trained models on Fakeddit, model checkpoints and the retrieved web pages.
The retrieval scripts are in `scripts/evidence/`; web results change over time, so a new retrieval will not match ours exactly.

## Results files

`results/` holds the numbers behind the paper, as produced on Kaggle (no checkpoints):

- `results/all_results_f1.md`, `results/all_results_f1.csv`: accuracy, fake-class P/R/F1, macro-F1 and AUC for every run (4k regime).
- `results/tables/`: raw tables written by the analysis scripts (scaling, robustness, calibration, efficiency, MediaEval,
  evidence and reverse-image evidence, leak diagnostics, QVL-LoRA 4k/20k stacks, round-2 and px512 tables, extensions,
  fusion heads, disagreement stacking, TRIAGE tables, event-disjoint check, Snopes text LoRA, cross-dataset adaptation
  `xdom_*`, text-LoRA fusion, TRIAGE + QVL-LoRA).
- `results/scores/`: per-post scores (see "Released artifacts").
- `results/checks/`: router audit, two-sided evidence statistics, unused Fakeddit posts, MIMoE-FND, FineFake, other LLM families,
  memorisation and dated evidence. The test rules were fixed in advance in `docs/PROTOCOL.md`; changes are listed in
  `docs/PROTOCOL_DEVIATIONS.md`. `finefake.md` has the full FineFake results (no posts or images are redistributed).
- `results/writeups/`: one write-up per experiment round, in run order (`week3_*` ... `week5_*`, `dec5_results.md`,
  `extensions_results.md`, `evidence_retrieval_results.md`, `qwenvl_lora_results.md`, `mediaeval_results.md`,
  `round_dec8_results.md` (final 20k stack + QVL-LoRA, 3 seeds: acc .906, F1 .891, AUC .966),
  `reverse_image_evidence_results.md`, `cross_dataset_results.md` (Dec 16-20)). File paths inside them refer to the original Kaggle working copies;
  the cleaned script of the same name lives under `scripts/`. Kaggle accounts are anonymised as "account A-D".

## Known differences from the paper runs

- The paper runs were driven from Kaggle notebooks; this repository contains the same scripts with paths made
  configurable and the notebook-only glue (session restore, job queues) removed. The pipelines give the run order.
- Web-search evidence and the 20k Fakeddit image pool depend on what was online in December 2026; an exact
  rerun of those parts is not possible.
- fp16 inference on T4 GPUs is not bit-exact across hardware; expect differences in the third decimal.

## Citation

See `CITATION.cff`. Please also cite the base paper (Setiawan et al., PLoS ONE 2025) and the dataset papers
(Fakeddit, Nakamura et al. 2020; MediaEval 2016 Verifying Multimedia Use, Boididou et al.).

## License

Code: MIT (see `LICENSE`). Datasets keep their original licenses and terms of use.
