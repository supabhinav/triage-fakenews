# Paper analyses: ablation, significance, error analysis (3 Dec 2026, final, after runs 10–11)

Script: `paper_ablation_analysis.py`. It runs on CPU and uses the saved probabilities.

- **FULL** is the late-fusion stack all+MLP + SigLIP-LoRA + CLIP-L-LoRA + DeBERTa + Qwen-3B. It is a per-seed logistic regression fitted on val logits.
- **Data:** Fakeddit test (n = 4,210) at threshold 0.5. Metrics are 5-seed means, and "Ens" is the 5-seed probability average.
- **Baseline:** our 5-seed reproduction of the paper's method, CLIP B/32 + LoRA r16, on the same splits.

## Table A: Ablation (remove one component at a time)

| Model | Acc (±sd) | Fake P | Fake R | Fake-F1 | Macro-F1 | AUC | Snopes AUC | Ens acc | Ens P | Ens F1 | Ens AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **FULL** | **0.884 ± 0.004** | 0.890 | 0.841 | 0.865 | 0.881 | 0.952 | 0.642 | 0.888 | 0.894 | 0.870 | 0.955 |
| − frozen CLIP+SigLIP fusion | 0.884 ± 0.004 | 0.891 | 0.842 | 0.865 | 0.882 | 0.952 | 0.665 | 0.886 | 0.893 | 0.867 | 0.955 |
| − SigLIP-so400m LoRA | 0.883 ± 0.004 | 0.891 | 0.838 | 0.864 | 0.881 | 0.952 | 0.635 | 0.890 | 0.898 | 0.872 | 0.955 |
| − CLIP ViT-L/14 LoRA | 0.877 ± 0.007 | 0.880 | 0.836 | 0.857 | 0.875 | 0.947 | 0.630 | 0.882 | 0.885 | 0.863 | 0.951 |
| − DeBERTa-v3-large | 0.881 ± 0.004 | 0.886 | 0.839 | 0.861 | 0.878 | 0.950 | 0.637 | 0.884 | 0.893 | 0.865 | 0.954 |
| − Qwen2.5-VL-3B | 0.874 ± 0.002 | 0.883 | 0.824 | 0.852 | 0.871 | 0.945 | 0.577 | 0.879 | 0.891 | 0.858 | 0.948 |
| + SigLIP LoRA v2 + CLIP-L LoRA v2 (7 inputs) | **0.886 ± 0.003** | **0.894** | 0.843 | **0.868** | **0.884** | **0.953** | 0.644 | 0.888 | 0.895 | 0.870 | **0.956** |
| **MIN-3: CLIP-L LoRA + DeBERTa + Qwen-3B** | 0.879 ± 0.003 | 0.886 | 0.835 | 0.860 | 0.877 | 0.948 | **0.666** | 0.884 | 0.893 | 0.865 | 0.952 |
| MIN-4: frozen fusion + CLIP-L + DeBERTa + Qwen-3B | 0.883 ± 0.004 | 0.891 | 0.838 | 0.864 | 0.881 | 0.952 | 0.635 | **0.890** | **0.898** | **0.872** | 0.955 |
| MIN-2: CLIP-L LoRA + Qwen-3B | 0.872 ± 0.003 | 0.879 | 0.826 | 0.851 | 0.870 | 0.943 | 0.662 | 0.878 | 0.885 | 0.858 | 0.947 |

## Table B: Each component alone

| Model | Acc (±sd) | Fake P | Fake R | Fake-F1 | Macro-F1 | AUC | Snopes AUC |
|---|---|---|---|---|---|---|---|
| Reproduced paper baseline: CLIP B/32 + LoRA r16 | 0.838 ± 0.012 | 0.843 | 0.782 | 0.810 | 0.834 | 0.908 | n/a* |
| Frozen CLIP+SigLIP fusion (all+MLP) | 0.858 ± 0.003 | 0.863 | 0.807 | 0.834 | 0.855 | 0.931 | 0.539 |
| SigLIP-so400m LoRA r16 | 0.851 ± 0.005 | 0.854 | 0.801 | 0.827 | 0.848 | 0.927 | 0.579 |
| CLIP ViT-L/14-336 LoRA r16 | 0.861 ± 0.003 | 0.865 | 0.812 | 0.837 | 0.858 | 0.932 | 0.596 |
| SigLIP LoRA v2 (all layers, r8) | 0.859 ± 0.004 | 0.871 | 0.799 | 0.833 | 0.855 | 0.931 | 0.555 |
| **CLIP-L LoRA v2 (all layers, r8)** | **0.865 ± 0.006** | 0.870 | 0.818 | 0.843 | 0.863 | 0.933 | 0.585 |
| DeBERTa-v3-large (text only) | 0.820 ± 0.005 | 0.825 | 0.754 | 0.787 | 0.816 | 0.890 | 0.563 |
| Qwen2.5-VL-3B zero-shot | 0.565 | 0.505 | 0.879 | 0.641 | 0.544 | 0.695 | 0.696 |

\*The baseline's Snopes probabilities were not saved in the Kaggle results. Week 1 reported its Snopes numbers separately.

## Table C: Significance (FULL ensemble vs the comparison ensemble)

The test is a paired bootstrap with 2,000 resamples (500 for AUC). Each p is the one-sided chance that FULL is not better. The McNemar test is exact, on correct and wrong predictions.

| Comparison | Δ Acc (p) | Δ Fake P (p) | Δ Fake-F1 (p) | Δ AUC (p) | McNemar: FULL-only right / other-only right (p) |
|---|---|---|---|---|---|
| **FULL vs reproduced CLIP+LoRA r16** | **+0.033 (<0.001)** | **+0.023 (<0.001)** | **+0.043 (<0.001)** | **+0.033 (<0.001)** | **243 / 103 (<0.001)** |
| FULL vs − frozen fusion | +0.002 (0.14) | +0.001 (0.41) | +0.003 (0.11) | +0.000 (0.26) | 46 / 36 (0.32) |
| FULL vs − SigLIP-LoRA | −0.002 (0.85) | −0.004 (0.94) | −0.002 (0.78) | +0.000 (0.38) | 30 / 38 (0.40) |
| FULL vs − CLIP-L-LoRA | +0.007 (0.015) | +0.009 (0.021) | +0.008 (0.018) | +0.005 (<0.001) | 89 / 61 (0.027) |
| FULL vs − DeBERTa | +0.004 (0.003) | +0.001 (0.37) | +0.005 (0.002) | +0.002 (<0.001) | 27 / 11 (0.014) |
| FULL vs − Qwen-3B | +0.009 (<0.001) | +0.003 (0.25) | +0.012 (<0.001) | +0.007 (<0.001) | 88 / 50 (0.002) |
| FULL + v2 models vs FULL | +0.000 (0.52) | +0.001 (0.26) | −0.000 (0.53) | +0.001 (<0.001) | 23 / 23 (1.0) |
| FULL vs MIN-3 (CLIP-L + DeBERTa + Qwen) | +0.004 (0.12) | +0.001 (0.45) | +0.005 (0.08) | +0.003 (0.006) | 101 / 84 (0.24) |
| FULL vs MIN-2 (CLIP-L + Qwen) | +0.010 (0.003) | +0.009 (0.04) | +0.012 (0.002) | +0.008 (<0.001) | 129 / 87 (0.005) |

Of the 346 test posts where FULL and the reproduced baseline disagree on correctness, FULL fixes 243 of the baseline's errors and breaks 103 of its correct predictions.

**What the ablation shows**
- **What matters:** CLIP-L-LoRA, Qwen-3B and DeBERTa each add significantly to the stack.
  - Qwen-3B is useless alone (0.565 accuracy) but is the largest single addition (+0.009 acc, +0.065 Snopes AUC). It is complementary rather than a strong classifier on its own.
  - DeBERTa's contribution shows in the ensemble (p = 0.003 on acc) even though its logistic-regression weight is small.
- **What is redundant:** the frozen fusion and SigLIP-LoRA add nothing once the others are present.
  - Dropping SigLIP-LoRA gives the best ensemble (0.890 acc / 0.898 P / 0.872 F1), so the paper can present a leaner 4-input model.
  - Dropping the frozen fusion raises Snopes AUC (0.642 → 0.665).
  - A minimal "CLIP-L + DeBERTa + Qwen" stack is worth testing once runs 10 and 11 finish.

## Table D: Error analysis (FULL 5-seed ensemble, test)

**Confusion matrix:** TN 2,161, FP 188, FN 283, TP 1,578. Most errors are missed fakes (FN > FP), which matches recall (0.84) being lower than precision (0.89).

**By title length:**

| Words | n | % fake | Acc |
|---|---|---|---|
| 0–5 | 1,224 | 56% | 0.877 |
| 6–10 | 1,707 | 39% | 0.899 |
| 11–15 | 891 | 38% | 0.880 |
| 16–25 | 300 | 44% | 0.877 |
| 26+ | 88 | 34% | 0.943 |

Very short titles (≤5 words) are both the most common fakes and among the hardest to classify.

**By confidence |p − 0.5|:**

| Confidence | n | Acc |
|---|---|---|
| ≤ 0.1 | 250 | 0.584 |
| 0.1–0.2 | 236 | 0.606 |
| 0.2–0.3 | 322 | 0.699 |
| 0.3–0.4 | 533 | 0.850 |
| 0.4–0.5 | 2,869 | 0.966 |

The model is well ordered by confidence. Its 2,869 most confident predictions (68%) are 96.6% accurate, so selective prediction or abstention is a possible discussion point.

**For qualitative examples:** the 200 most confident errors are saved in Kaggle `results/paper_top_errors.csv`.

## Final takeaways for the paper (runs 10–11 included)
- **Recommended headline model: MIN-3 = CLIP-L LoRA + DeBERTa + Qwen-3B.**
  - It is statistically indistinguishable from the 5- and 7-input stacks on accuracy, precision and F1 (p ≥ 0.08).
  - It has the best Snopes AUC of any stack (0.666).
  - It is the simplest story: one fine-tuned vision-language model, one text model and one zero-shot VLM.
  - It already beats every metric in the paper: 0.879 acc, 0.886 P, 0.835 R, 0.860 F1, and 0.884 / 0.893 / 0.865 as an ensemble.
- **The top number to report:** the 7-input stack, at 0.886 acc, 0.894 P and 0.868 F1 (5-seed mean).
- **More vision backbones are saturated.** Adding the v2 LoRA models changes nothing (McNemar 23/23, p = 1.0). The single models improve with all-layer LoRA (CLIP-L v2 0.865, SigLIP v2 0.859), but the stack does not.
- **Qwen-3B is the key complementary signal.** Removing it costs the most, even though it is near chance on its own.
- **Remaining:** the Snopes cross-domain and LLM-scaling table, then the paper-ready doc.
