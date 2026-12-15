# Week 4, run 4: Qwen2.5-32B-Instruct knowledge scorer on Snopes (3 Dec 2026)

Kaggle notebook, Version 6 (Quick Save with output). Source: `kaggle/week4_run4b_32b.ipynb`. Model: `unsloth/Qwen2.5-32B-Instruct-bnb-4bit` (pre-quantized nf4, split over 2x T4). Zero-shot next-token p(Yes)/p(No), no training. Snopes = 412 posts (70.9% fake). The Fakeddit side was not scored for 32B: one prompt over 412 posts took about 27 min, so all 8,210 Fakeddit posts would need about 9 GPU-hours per prompt.

## Snopes zero-shot AUC, singles

| Scorer | Snopes AUC |
|---|---|
| **Qwen2.5-32B fact** | **0.793** (new best single) |
| Qwen2.5-32B claim | 0.776 |
| Qwen2.5-14B fact | 0.754 |
| Qwen2.5-VL-7B claim_text (old baseline) | 0.748 |
| Qwen2.5-7B claim | 0.732 |
| Qwen2.5-14B claim | 0.720 |
| Qwen2.5-7B fact | 0.714 |
| Qwen2.5-VL-3B claim_true | 0.696 |
| Qwen2.5-VL-7B claim_true | 0.670 |

The singles use the corrected logit (clip 1e-15), so 14B fact reads 0.754 here vs 0.757 in the run 3 table (unclipped). Scale helps consistently: fact prompt 7B 0.714, 14B 0.754, 32B 0.793.

## Ensembles (mean logit or mean rank, no training)

| Ensemble | logit | rank |
|---|---|---|
| **VL-7B text + 14B fact + 32B fact** | **0.795** | 0.791 |
| 14B + 32B fact | 0.792 | 0.789 |
| 32B claim + fact | 0.789 | 0.792 |
| all knowledge (9 scorers) | 0.784 | 0.778 |
| all text LLMs | 0.782 | 0.778 |

Bootstrap (2,000 resamples), best ensemble vs VL-7B claim_text (0.748): **+0.048 AUC, 95% CI [0.016, 0.081], p = 0.003.** This is the first Snopes gain that is significant.

## Takeaways
1. Cross-domain (Snopes) performance scales with LLM size: 0.748 (VL-7B) → 0.757 (14B) → 0.793 (32B), all zero-shot.
2. The fact-checker persona beats the plain "is this claim true?" prompt at 14B and 32B, but not at 7B.
3. A small 3-model knowledge ensemble reaches 0.795, which is significantly above the week-4 baseline. Adding the weaker scorers ("all knowledge") hurts slightly.
4. For comparison, the base paper's Snopes figure is about majority-class level, and our best in-domain CLIP/SigLIP fusion gets 0.54–0.60 on Snopes.

## Ops notes
- The first try failed: the old session had about 94 GB of model caches in /root/.cache. Kaggle then made / read-only (only /kaggle/working stays writable). The fix was a Factory reset, plus the pre-quantized 32B (19 GB instead of 65 GB).
- After a factory reset, bitsandbytes is missing. W8 now pip-installs it. If transformers was already imported, restart the kernel.
- K2 now also copies `qwen7b_*`, `llm*`, `week4_*` files from /kaggle/input, so attaching this notebook's own output as input reuses all earlier scores.
