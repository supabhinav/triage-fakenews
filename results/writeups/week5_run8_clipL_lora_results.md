# Week 5, run 8: CLIP ViT-L/14-336 + LoRA r16, stacked into late fusion (3 Dec 2026)

Kaggle notebook on 2× T4. Training code: `week5_clipL_lora.py`. Fusion and statistics: `week5_w10s_analysis.py`, the same analysis as run 7.
- **CLIP-L setup:** openai/clip-vit-large-patch14-336 with LoRA r16 on q and v in both towers, plus an MLP head on [v, t, v·t].
- **Splits:** 5 seeds, the same as before. Test is the fixed Fakeddit set of 4,210 posts. Snopes has 412 posts.
- **Fusion:** the late-fusion step fits a logistic regression on each seed's val set, using the logits of its inputs.

## Fakeddit test at threshold 0.5 (mean ± sd over 5 seeds)

| Model | Acc | Fake precision | Fake recall | Fake-F1 | Macro-F1 | AUC | Snopes AUC |
|---|---|---|---|---|---|---|---|
| CLIP-L LoRA r16 alone | 0.861 ± 0.003 | 0.865 ± 0.010 | 0.812 | 0.837 | 0.858 | 0.932 | 0.596 |
| Late: all+MLP + Qwen-3B (week 3) | 0.866 | 0.870 | 0.819 | 0.843 | 0.863 | 0.938 | 0.594 |
| Late: all+MLP + SigLIP-LoRA + Qwen-3B (run 7) | 0.871 | 0.873 | 0.828 | 0.850 | 0.868 | 0.944 | 0.621 |
| Late: all+MLP + CLIP-L-LoRA + Qwen-3B | 0.880 ± 0.003 | **0.887 ± 0.009** | 0.834 | 0.860 ± 0.005 | 0.877 | 0.950 | 0.629 |
| **Late: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B** | **0.881 ± 0.004** | **0.886 ± 0.010** | **0.839** | **0.861 ± 0.005** | **0.878** | **0.950** | **0.637** |
| Late: all+MLP + SigLIP + CLIP-L (no Qwen) | 0.873 | 0.882 | 0.823 | 0.851 | 0.870 | 0.943 | 0.575 |

## The same models as 5-seed probability ensembles, threshold 0.5

| Model | Acc | Fake precision | Fake recall | Fake-F1 | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| CLIP-L LoRA | 0.867 | 0.872 | 0.818 | 0.845 | 0.864 | 0.936 |
| all+MLP + CLIP-L + Qwen-3B | **0.885** | **0.893** | 0.840 | **0.866** | **0.883** | 0.953 |
| all+MLP + SigLIP + CLIP-L + Qwen-3B | 0.884 | 0.893 | 0.839 | 0.865 | 0.882 | **0.954** |

## Significance
I ran a paired bootstrap on test, with 2,000 resamples, averaged over seeds. It compares the 4-input stack (SigLIP + CLIP-L + Qwen) with the week-3 late fusion:
- accuracy: +0.0153, 95% CI [0.0104, 0.0205], p < 0.001
- AUC: +0.0126, CI [0.0100, 0.0153], p < 0.001
- fake-F1: +0.0184, CI [0.0126, 0.0250], p < 0.001

## Against the paper's best (Setiawan et al. 2025, CLIP+LoRA r16)
- **Accuracy:** 0.881 for the 5-seed mean and 0.885 for the ensemble. The paper reports about 0.83. Beaten.
- **Fake precision at 0.5:** 0.886 ± 0.010 for the 5-seed mean and 0.893 for the ensemble. The paper reports 0.881. Beaten. The single-seed spread (sd 0.010) means one or two individual seeds land just under 0.881. The mean and the ensemble are both above it.
- **Fake recall:** 0.839 for the mean and 0.840 for the ensemble. The paper reports 0.794 in Table 7. Beaten.
- **Fake-F1:** 0.861 for the mean and 0.866 for the ensemble. The paper's Table 7 gives 0.794, and its conclusion claims 0.86. Both are beaten.
- **AUC:** 0.950 for the mean and 0.954 for the ensemble.

## Notes
- CLIP-L alone (0.861) is the strongest single model so far, ahead of SigLIP-LoRA (0.851) and frozen all+MLP (0.858). The stacked logistic regression gains most from CLIP-L.
- Adding SigLIP on top of CLIP-L adds little on Fakeddit (+0.001 acc) and helps Snopes (0.629 → 0.637).
- A val-tuned threshold raises F1 (0.866 for CLIP-L + Qwen) but lowers precision. The 0.5 threshold is used for the comparison with the paper.
- Next: DeBERTa-v3-large text-only (run 9, 2 of 5 seeds done) and SigLIP LoRA v2 (run 10) are queued on both GPUs. They will be stacked once they finish.
