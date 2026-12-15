# Week 4, run 2: Qwen2.5-VL-7B on all of Fakeddit + fusion (2 Dec 2026)

Kaggle notebook, Version 3 (Quick Save with output). Fakeddit test = 4,210 posts, 5 seeds. Snopes = 412 posts, zero-shot transfer.

## Zero-shot knowledge scores (AUC)

| Scorer | Fakeddit test | Snopes |
|---|---|---|
| Qwen-3B post_fake | 0.647 | 0.647 |
| Qwen-3B claim_true | 0.695 | 0.696 |
| Qwen-7B claim_text (text only) | 0.632 | **0.748** |
| Qwen-7B claim_true | 0.679 | 0.670 |

The best scorer on Snopes is the weakest on Fakeddit. The two datasets reward different signals.

## Fusion (mean ± sd over 5 seeds)

| Model | Fakeddit acc | Fakeddit AUC | Snopes acc | Snopes AUC |
|---|---|---|---|---|
| all + MLP (week 2) | 0.858 ± .003 | 0.931 | 0.532 | 0.539 |
| all + Qwen-3B + MLP | 0.861 ± .002 | 0.934 | 0.547 | 0.552 |
| Qwen-3B + 7B only + MLP | 0.677 ± .003 | 0.749 | 0.591 | 0.627 |
| all + Qwen-3B + 7B + MLP | 0.859 ± .002 | 0.934 | 0.547 | 0.566 |
| **Late fusion all+MLP + Qwen-3B (week 3, best)** | **0.866 ± .006** | **0.937** | 0.575 | 0.595 |
| Late fusion all+MLP + Qwen-3B + 7B | 0.865 ± .004 | 0.936 | 0.597 | 0.597 |
| Late fusion all+MLP + 7B claim_text | 0.858 ± .004 | 0.931 | 0.571 | 0.575 |

Late-fusion LR weights for 4q (seed 0) were all 0.90, q3_post 0.04, q3_true -0.05, q7_text -0.12, q7_true 0.26. Training on Fakeddit learns to ignore the 7B text score, which is the one that transfers.

## Bootstrap (Fakeddit test, 2,000 resamples)

| Comparison | Δ acc | Δ AUC |
|---|---|---|
| late 4q vs all+MLP | +0.0111 [.0050, .0176] p=.0005 | +0.0061 [.0037, .0085] p<.001 |
| late 4q vs week-3 late 2q | -0.0022 [-.0071, .0026] p=.84 | -0.0005 [-.0019, .0010] p=.74 |
| all+q3+q7 MLP vs all+MLP | +0.0067 [.0024, .0112] p=.002 | +0.0039 [.0026, .0052] p<.001 |

## Takeaways
1. Adding the 7B scores does not improve Fakeddit. Week-3 late fusion (0.866 / 0.937) is still the best in-domain model.
2. Any fusion trained on Fakeddit drags Snopes down to about 0.55–0.60 AUC. Zero-shot knowledge scoring alone gives 0.748.
3. Paper angle: in-domain fusion and cross-domain robustness pull in opposite directions. A deployable detector needs a domain-aware switch or ensemble rather than one trained head.

Next (run 3, started 2 Dec 2026): text-only LLM knowledge scorers (Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct 4-bit), knowledge ensembles, Snopes bootstrap against the 0.748 baseline.
