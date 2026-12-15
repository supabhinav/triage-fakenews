# Week 5, run 7: SigLIP-so400m + LoRA r16, then late fusion (3 Dec 2026)

Kaggle notebook, interactive session on 2× T4. Training ran as detached processes started from the console, because Run All stalled before the training cell.
- Code: `kaggle/week5_siglip_lora.py` (training) and `week5_w10s_analysis.py` (fusion, threshold, ensemble, bootstrap).
- Training setup: SigLIP-so400m-patch14-384 (fp16 base), LoRA r16 / alpha 32 on q,v in both towers, MLP head on [v, t, v·t]. 6 epochs max with patience 2 on val macro-F1, about 55 min per seed per T4.
- Splits: 5 seeds (train 3,600 / val 400). Test is the fixed 4,210-post Fakeddit test set; Snopes has 412 posts.
- Late fusion: a logistic regression fitted on each seed's val set, over the logits of the inputs.
- "Tuned" rows use a threshold chosen on out-of-fold val predictions to maximise fake-F1. "5-seed ens" averages the 5 seeds' test probabilities and thresholds at 0.5.

## Fakeddit test, threshold 0.5 (mean of 5 seeds)

| Model | Acc | Fake precision | Fake recall | Fake-F1 | Macro-F1 | AUC | Snopes AUC |
|---|---|---|---|---|---|---|---|
| SigLIP-so400m LoRA r16 (alone) | 0.851 ± 0.005 | 0.854 | 0.801 | 0.827 | 0.848 | 0.927 | 0.579 |
| Late: all+MLP + Qwen-3B (week-3 best) | 0.866 ± 0.005 | 0.870 | 0.819 | 0.843 | 0.863 | 0.938 | 0.594 |
| **Late: all+MLP + SigLIP-LoRA + Qwen-3B** | **0.871 ± 0.006** | **0.873** | **0.828** | **0.850** | **0.868** | **0.944** | **0.621** |

## Same models as 5-seed ensembles

| Model | Acc | Fake precision | Fake recall | Fake-F1 | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| SigLIP-LoRA ens | 0.860 | 0.863 | 0.811 | 0.836 | 0.857 | 0.931 |
| Week-3 late fusion ens | 0.872 | 0.878 | 0.826 | 0.851 | 0.870 | 0.941 |
| **New late fusion ens** | **0.877** | **0.879** | **0.836** | **0.857** | **0.874** | **0.947** |

A threshold tuned for fake-F1 moves the new fusion to 0.853 fake-F1, but precision falls to 0.854. Precision and F1 trade off, so the default 0.5 threshold stays.

## Significance (paired bootstrap on test, 2,000 resamples, mean over seeds)
Compared with the week-3 late fusion, the new late fusion gains:
- accuracy: **+0.0053, 95% CI [0.0018, 0.0088], p = 0.002**
- AUC: **+0.0060, CI [0.0040, 0.0079], p < 0.001**
- fake-F1: **+0.0068, CI [0.0028, 0.0113], p < 0.001**

## Versus the paper's best (Setiawan et al. 2025)
- **Accuracy:** new best, 0.871 single / 0.877 ensemble, against the paper's ~0.83. AUC is also a new best for us, at 0.944 / 0.947.
- **Fake precision at 0.5:** 0.873 single / 0.879 ensemble, against the paper's 0.881. Still 0.002 short.
- **Fake-F1:** 0.850 single / 0.857 ensemble, against the 0.86 claimed in the paper's conclusion. Still 0.003 short.
- Runs 8 (CLIP ViT-L/14-336 LoRA) and 9 (DeBERTa-v3-large, text only) are queued to close both gaps by adding more diverse models to the stack.

## Notes
- On its own, SigLIP-LoRA is no better than the frozen-feature all+MLP fusion (0.851 vs 0.858). Its value is diversity: the LR gives it real weight, and both the fused and the Snopes numbers improve.
- Val accuracy ran about 2–3 points higher than test for this model (val 0.885 vs test 0.859 on seed 1). Treat single-split val numbers as optimistic.
