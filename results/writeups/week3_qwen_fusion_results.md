# Week 3: Qwen2.5-VL knowledge scores + fusion (Kaggle run, 2026-12-02)

Run: a Kaggle notebook, Version 1 ("full run: claim_true + qwen fusion"), GPU T4 x2, 1271 s, success.
Saved outputs: results/week3_qwen_fusion.csv, results/qwen_fakeddit_claim_true.csv (8,210 rows, 1 NaN -> 0.5), probs_* files.

Reproduction check on Kaggle: splits identical to Colab splits.json; all+MLP 0.858 +- 0.003 (AUC 0.931); Snopes Qwen AUC post_fake .647 / claim_true .696 / claim_text .691, same as Colab.

Fakeddit test = 4,210 (authors' validation); Snopes = 412 zero-shot transfer. Mean +- sd over 5 seeds.

| Model | FK acc | FK macro-F1 | FK AUC | SN acc | SN macro-F1 | SN AUC |
|---|---|---|---|---|---|---|
| all + MLP (Week 2 best) | 0.858 +- .003 | 0.855 | 0.931 | 0.532 | 0.506 | 0.539 |
| Qwen scores only + MLP | 0.674 | 0.664 | 0.743 | 0.642 | 0.617 | 0.692 |
| all + Qwen + MLP (early fusion) | 0.861 +- .002 | 0.858 | 0.934 | 0.547 | 0.521 | 0.552 |
| all + Qwen + linear | 0.843 +- .018 | 0.841 | 0.921 | 0.551 | 0.519 | 0.549 |
| **Late fusion: all+MLP + Qwen (LR on val)** | **0.866 +- .006** | **0.863** | **0.937** | 0.575 | 0.550 | 0.595 |
| Qwen zero-shot post_fake | 0.598 | 0.505 | 0.647 | 0.495 | 0.495 | 0.647 |
| Qwen zero-shot claim_true | 0.565 | 0.544 | 0.695 | 0.706 | 0.591 | 0.696 |

Paired bootstrap vs all+MLP on Fakeddit test (2,000 resamples):
- all+Qwen+MLP: acc +0.0073 (95% CI 0.0040 to 0.0107, p<0.001); AUC +0.0017 (CI 0.0008 to 0.0027, p=0.0005)
- late fusion: acc +0.0134 (95% CI 0.0081 to 0.0190, p<0.001); AUC +0.0066 (CI 0.0046 to 0.0088, p<0.001)

Takeaways
- Late fusion is the new best on Fakeddit: 0.866 acc / 0.937 AUC, significantly above all+MLP (and well above the paper's 0.814 reproduced baseline).
- Cross-domain (Snopes) remains the weak spot: trained fusions stay near 0.55-0.60 AUC, while Qwen alone (zero-shot claim_true 0.696, Qwen+MLP 0.692) transfers much better. Fusion training on Fakeddit learns to down-weight Qwen, which hurts transfer; this is the next thing to attack (e.g. domain-robust weighting, few-shot calibration on Snopes).
