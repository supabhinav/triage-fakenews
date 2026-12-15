# All experiments: Accuracy, Precision, Recall, F1, AUC vs the base paper (3 Dec 2026)

Base paper: Setiawan et al., PLoS One 2025 (CLIP + LoRA, Fakeddit subset + Snopes medical).
Our numbers are recomputed from the saved prediction scores (Kaggle `Kaggle notebook` output, Version 8), with no GPU reruns.
The recompute matches the saved results exactly: Week 3 late fusion AUC is 0.9376 both times, and the router routing rates match run 6.

**Metric definitions.** "Prec / Rec / F1" are for the **fake** class (positive = fake). This is the definition the paper's Tables 4 to 7 follow: P 0.875 and R 0.727 give F1 0.794. Macro-F1 averages the real-class F1 and the fake-class F1. Trained models are mean ± sd over 5 seeds. Fakeddit test = the authors' 4,210-post validation split. Snopes = 412 posts with zero-shot transfer.

**Thresholds.**
- **0.5**: default, no tuning.
- **val-tuned**: the threshold that maximises macro-F1 on each seed's 400 val posts. Only models with saved val scores get this.
- **tuned on Fakeddit train**: zero-shot LLM scores, threshold tuned on the 4,000 training posts (no training involved).
- **Snopes 5-fold CV tuned**: the threshold is tuned on 4/5 of Snopes and applied to the held-out 1/5 (out-of-fold). Snopes has no separate val set. This uses Snopes labels for one scalar only, so treat it as "calibrated", not pure zero-shot.
- **test 5-fold CV tuned**: the same idea on Fakeddit test, used only where no train or val scores exist (32B, untrained blends, router).

## 1. Scoreboard: every metric the paper reports, best vs best

| # | Paper metric (where) | Paper best | Our best | Our model (threshold) | Beat? |
|---|---|---|---|---|---|
| 1 | Fakeddit accuracy (T7, LoRA r=16) | 0.833 | **0.867** | Late fusion all+MLP + VL-3B + VL-7B (val-tuned); 0.866 ± .006 at 0.5 for W3 late fusion | ✅ +3.4 pt |
| 2 | Fakeddit F1, fake class (T7, LoRA r=16) | 0.794 | **0.848** | Same late fusion (val-tuned); 0.844 at 0.5 | ✅ +5.4 pt |
| 2b | F1 "86.02%" (paper's Conclusion; contradicts its own Table 7) | 0.860 | 0.848 fake-F1 / **0.865 macro-F1** | Same | ⚠️ Fake-F1 not beaten. Macro-F1 beats it, but that is a different metric. |
| 3 | Fakeddit precision (T7, LoRA r=8) | 0.881 | 0.870 at 0.5; **0.888 ± .010** with val-chosen thr | W3 late fusion. The threshold is picked on val for val-precision ≥ 0.90 (thr ≈ 0.58), and at that thr test recall = 0.787 and acc = 0.862. | ❌ at 0.5 / ✅ at a val-chosen high-precision threshold |
| 4 | Fakeddit recall (T4/T5, frozen concat) | 0.742 | **0.841** | Late fusion 4 scores (val-tuned); 0.820 at 0.5 | ✅ +9.9 pt |
| 5 | Fakeddit text-only acc / F1 (T1 0.769; T4 0.761 / 0.726) | 0.769 / 0.726 | **0.787 / 0.751** | CLIP ViT-B/16 frozen text | ✅ |
| 6 | Fakeddit image-only acc / F1 (T1 0.754; T4 0.745 / 0.689) | 0.754 / 0.689 | **0.780 / 0.721** | SigLIP-so400m frozen image | ✅ |
| 7 | ALIGN acc / P / R / F1 (T5) | 0.771 / 0.764 / 0.697 / 0.729 | **0.795 / 0.808 / 0.703 / 0.751** | ALIGN frozen concat | ✅ all four |
| 8 | Hybrid "All" (CLIP+ResNet+DistilBERT, T6) acc / F1 | 0.807 / 0.768 | **0.858 / 0.834** | Our fusion all + MLP (CLIP + SigLIP) | ✅ |
| 9 | Snopes accuracy, text only (T3) | 0.714 | **0.726** at 0.5 (no tuning) / **0.748** CV-tuned | Qwen2.5-32B claim (0.5); Qwen2.5-32B fact (CV-tuned) | ✅ +1.2 / +3.4 pt |
| 10 | Snopes accuracy, text + image (T3) | 0.536 | **0.716** at 0.5 / **0.748** | Domain router (multimodal system: CLIP/SigLIP fusion + LLM branch); per-branch calibrated | ✅ +18 to 21 pt |
| 11 | Snopes accuracy, image only (T3) | 0.438 | n/a | Not run as a separate image-only Snopes row | – |
| — | AUC, macro-F1 (anywhere) | not reported | Fakeddit 0.938 / 0.865, Snopes 0.795 / 0.711 | | Our extra metrics |

**Gaps to target next**
1. **Precision at the default threshold (0.870 vs 0.881).** We beat it only by moving the threshold. Paper precision comes with recall 0.69 to 0.73, while ours is at recall 0.79 to 0.82. At the paper's recall level our late fusion has precision 0.911 to 0.925 (read off the test PR curve for reference, not a claim). The clean claim is row 3: a threshold chosen on val only, which wins on P, R, F1 and acc at once.
2. **"86.02% F1" in the paper's Conclusion.** It conflicts with Table 7 (0.794). If a reviewer quotes it, our fake-F1 of 0.848 is 1.2 pt short. Point out the inconsistency, and/or push fake-F1 above 0.86.
3. **Snopes accuracy is close to the majority class (0.709).** The paper's 0.714 is itself majority level. Our 0.726 to 0.748 is better, but the strong Snopes evidence is AUC (0.795 vs 0.5 for majority) and macro-F1 (0.71 vs 0.42). Report those alongside accuracy.
4. **Snopes image-only (paper 0.438)** has no matching row from us. It is trivial to beat (below chance), but add it for completeness.

## 2. Like-for-like with each paper table (same recipe, our 5-seed reproduction, Fakeddit test, thr 0.5)

| Config | Paper Acc / P / R / F1 | Ours Acc / P / R / F1 (mean ± sd over 5 seeds) | AUC |
|---|---|---|---|
| CLIP frozen concat (T4) | 0.814 / 0.821 / 0.742 / 0.779 | **0.830 / 0.831 / 0.772 / 0.801** (± .002 / – / – / .004) | 0.904 |
| CLIP frozen text (T4) | 0.761 / 0.736 / 0.716 / 0.726 | **0.779 / 0.774 / 0.708 / 0.739** | 0.861 |
| CLIP frozen image (T4) | 0.745 / 0.748 / 0.638 / 0.689 | **0.768 / 0.807 / 0.628 / 0.705** | 0.833 |
| ALIGN concat (T5) | 0.771 / 0.764 / 0.697 / 0.729 | **0.795 / 0.808 / 0.703 / 0.751** | 0.864 |
| CLIP + LoRA r=4 (T7) | 0.823 / 0.880 / 0.693 / 0.775 | **0.839 / 0.840 / 0.786 / 0.812** | 0.913 |
| CLIP + LoRA r=8 (T7) | 0.823 / 0.881 / 0.694 / 0.776 | **0.844 / 0.848 / 0.789 / 0.818** | 0.912 |
| **CLIP + LoRA r=16 (T7, paper's best)** | 0.833 / 0.875 / 0.727 / 0.794 | **0.838 ± .011 / 0.842 / 0.782 / 0.810 ± .012** | 0.908 |
| Paper recipe taken literally (50 iterations, frozen concat) | (0.814) | 0.607 / 0.584 / 0.402 / 0.471 | 0.638 |

LoRA r=16 already exists with 5 seeds on our splits (Week 1). No rerun is needed for this comparison. Our LoRA beats the paper's on acc, R and F1, but **not on precision**, because the paper's LoRA runs sit at a stricter operating point. At the paper's r=16 recall (0.727), our r=16 precision is 0.879 (paper 0.875).

Snopes transfer of the Week-1 Fakeddit-trained probes (paper T3 analogue). Probabilities were not saved, so P and F1 are derived from the mean acc and recall:

| Model | Paper acc | Our acc | Our rec | ≈Prec | ≈F1 | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| probe text | 0.714 | 0.450 ± .031 | 0.342 | 0.743 | 0.468 | 0.449 | 0.554 |
| probe image | 0.438 | 0.458 ± .012 | 0.373 | 0.730 | 0.494 | 0.455 | 0.520 |
| probe concat | 0.536 | 0.475 ± .026 | 0.405 | 0.735 | 0.522 | 0.469 | 0.550 |
| LoRA r=8 | – | 0.456 ± .031 | 0.338 | 0.762 | 0.468 | 0.454 | 0.569 |
| majority (always fake) | | 0.709 | 1.000 | 0.709 | 0.830 | 0.415 | 0.500 |

Note: on Snopes the trivial "always fake" classifier already gets fake-F1 0.830 and acc 0.709. Fake-F1 and accuracy are therefore not informative there. Use macro-F1 and AUC.

## 3. Headline rows (best per family)

| Model | Fakeddit Acc / F1 / Macro-F1 / AUC | Snopes Acc / F1 / Macro-F1 / AUC (thr 0.5 → CV-tuned) |
|---|---|---|
| Paper best (CLIP + LoRA r=16) | 0.833 / 0.794 / – / – | text-only acc 0.714 |
| CLIP + LoRA r=16 (ours) | 0.838 / 0.810 / 0.834 / 0.908 | – |
| Fusion all + MLP (W2) | 0.858 / 0.834 / 0.855 / 0.931 | 0.532 / 0.619 / 0.506 / 0.539 → acc 0.621, macro-F1 0.526 |
| **Late fusion all+MLP + VL-3B (W3 best)** | **0.866 / 0.844 / 0.863 / 0.938** | 0.575 / 0.656 / 0.550 / 0.596 → 0.657 / 0.581 |
| Qwen2.5-32B fact, zero-shot | 0.444 / 0.611 / 0.318 / 0.555 | 0.716 / 0.830 / 0.482 / 0.793 → **0.748 / 0.814 / 0.711** |
| Knowledge ens (VL-7B text + 14B + 32B fact) | 0.444 / 0.612 / 0.315 / 0.663 | 0.716 / 0.831 / 0.469 / **0.795** → 0.740 / 0.814 / 0.692 |
| **Domain router (cv5) + per-branch calibrated thr** | **0.858 / 0.834 / 0.855 / 0.932** | **0.748 / 0.820 / 0.699 / 0.790** |

Zero-shot LLMs at threshold 0.5 call almost everything fake (recall 0.97 to 0.99), which is the saturation noted in run 3. Their accuracy and macro-F1 at 0.5 are therefore near majority level. Tuning the threshold fixes this (Snopes macro-F1 0.48 → 0.71), and AUC does not depend on the threshold.

## 4. Full table: every experiment

Also saved as CSV: `kaggle/f1/all_results_f1.csv` (184 rows, with sds). Code: `kaggle/f1/compute_all_f1.py` and `kaggle/f1/precision_operating_point.py`.
Not included: the Week-2 Snopes few-shot rows (only summary means were saved; see `snopes_fewshot.csv` / `week4_snopes.csv` in the Kaggle output). In short, the best few-shot result is Qwen-7B features with k=100: acc 0.679, F1 0.747, macro-F1 0.652, AUC 0.734. This is below zero-shot 32B.

### Fakeddit (test = 4,210 posts, 44.2% fake)

| Wk | Model | Threshold | Acc | Prec (fake) | Rec (fake) | F1 (fake) | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| W1 | CLIP ViT-B/32 frozen concat | 0.5 | 0.830 ± 0.002 | 0.831 ± 0.007 | 0.772 ± 0.012 | 0.801 ± 0.004 | 0.826 ± 0.002 | 0.904 ± 0.001 |
| W1 | CLIP ViT-B/32 frozen concat [paper recipe, literal 50 iters] | 0.5 | 0.607 ± 0.035 | 0.584 ± 0.069 | 0.402 ± 0.093 | 0.471 ± 0.067 | 0.578 ± 0.039 | 0.638 ± 0.059 |
| W1 | CLIP ViT-B/32 frozen text | 0.5 | 0.779 ± 0.004 | 0.774 ± 0.012 | 0.708 ± 0.020 | 0.739 ± 0.008 | 0.774 ± 0.005 | 0.861 ± 0.008 |
| W1 | CLIP ViT-B/32 frozen text [paper recipe, literal 50 iters] | 0.5 | 0.567 ± 0.022 | 0.504 ± 0.035 | 0.426 ± 0.167 | 0.451 ± 0.113 | 0.543 ± 0.046 | 0.578 ± 0.048 |
| W1 | CLIP ViT-B/32 frozen image | 0.5 | 0.768 ± 0.006 | 0.807 ± 0.036 | 0.628 ± 0.041 | 0.705 ± 0.013 | 0.757 ± 0.006 | 0.833 ± 0.004 |
| W1 | CLIP ViT-B/32 frozen image [paper recipe, literal 50 iters] | 0.5 | 0.564 ± 0.018 | 0.510 ± 0.034 | 0.349 ± 0.086 | 0.410 ± 0.061 | 0.531 ± 0.026 | 0.564 ± 0.028 |
| W1 | CLIP ViT-B/16 frozen concat | 0.5 | 0.828 ± 0.001 | 0.825 ± 0.012 | 0.774 ± 0.020 | 0.799 ± 0.005 | 0.824 ± 0.002 | 0.903 ± 0.002 |
| W1 | CLIP ViT-B/16 frozen concat [paper recipe, literal 50 iters] | 0.5 | 0.602 ± 0.013 | 0.576 ± 0.028 | 0.392 ± 0.091 | 0.460 ± 0.064 | 0.571 ± 0.026 | 0.626 ± 0.025 |
| W1 | CLIP ViT-B/16 frozen text | 0.5 | 0.787 ± 0.012 | 0.776 ± 0.018 | 0.728 ± 0.030 | 0.751 ± 0.016 | 0.782 ± 0.013 | 0.863 ± 0.013 |
| W1 | CLIP ViT-B/16 frozen text [paper recipe, literal 50 iters] | 0.5 | 0.538 ± 0.023 | 0.472 ± 0.035 | 0.458 ± 0.109 | 0.462 ± 0.075 | 0.527 ± 0.034 | 0.542 ± 0.046 |
| W1 | CLIP ViT-B/16 frozen image | 0.5 | 0.764 ± 0.007 | 0.783 ± 0.029 | 0.648 ± 0.025 | 0.708 ± 0.005 | 0.755 ± 0.005 | 0.829 ± 0.003 |
| W1 | CLIP ViT-B/16 frozen image [paper recipe, literal 50 iters] | 0.5 | 0.547 ± 0.016 | 0.482 ± 0.027 | 0.322 ± 0.046 | 0.385 ± 0.036 | 0.513 ± 0.018 | 0.541 ± 0.023 |
| W1 | ALIGN frozen concat | 0.5 | 0.795 ± 0.013 | 0.808 ± 0.011 | 0.703 ± 0.031 | 0.751 ± 0.019 | 0.788 ± 0.014 | 0.864 ± 0.012 |
| W1 | ALIGN frozen concat [paper recipe, literal 50 iters] | 0.5 | 0.609 ± 0.017 | 0.595 ± 0.039 | 0.367 ± 0.064 | 0.451 ± 0.049 | 0.573 ± 0.024 | 0.631 ± 0.021 |
| W2 | SigLIP-base frozen concat | 0.5 | 0.807 ± 0.005 | 0.823 ± 0.009 | 0.719 ± 0.020 | 0.767 ± 0.009 | 0.801 ± 0.006 | 0.878 ± 0.004 |
| W2 | SigLIP-base frozen text | 0.5 | 0.755 ± 0.003 | 0.761 ± 0.016 | 0.653 ± 0.019 | 0.702 ± 0.005 | 0.747 ± 0.003 | 0.830 ± 0.003 |
| W2 | SigLIP-base frozen image | 0.5 | 0.759 ± 0.005 | 0.802 ± 0.011 | 0.605 ± 0.029 | 0.689 ± 0.015 | 0.746 ± 0.008 | 0.817 ± 0.006 |
| W2 | SigLIP-so400m frozen concat | 0.5 | 0.825 ± 0.003 | 0.823 ± 0.022 | 0.772 ± 0.033 | 0.796 ± 0.009 | 0.822 ± 0.004 | 0.899 ± 0.001 |
| W2 | SigLIP-so400m frozen text | 0.5 | 0.777 ± 0.003 | 0.769 ± 0.021 | 0.711 ± 0.036 | 0.738 ± 0.009 | 0.772 ± 0.003 | 0.852 ± 0.003 |
| W2 | SigLIP-so400m frozen image | 0.5 | 0.780 ± 0.003 | 0.821 ± 0.008 | 0.643 ± 0.015 | 0.721 ± 0.007 | 0.770 ± 0.004 | 0.845 ± 0.001 |
| W1 | CLIP-B/32 + LoRA r=4 | 0.5 | 0.839 ± 0.006 | 0.840 ± 0.021 | 0.786 ± 0.029 | 0.812 ± 0.009 | 0.835 ± 0.006 | 0.913 ± 0.004 |
| W1 | CLIP-B/32 + LoRA r=8 | 0.5 | 0.844 ± 0.005 | 0.848 ± 0.012 | 0.789 ± 0.007 | 0.818 ± 0.005 | 0.841 ± 0.005 | 0.912 ± 0.003 |
| W1 | CLIP-B/32 + LoRA r=16 | 0.5 | 0.838 ± 0.011 | 0.842 ± 0.037 | 0.782 ± 0.039 | 0.810 ± 0.012 | 0.834 ± 0.011 | 0.908 ± 0.007 |
| W2 | Fusion CLIP concat + linear | 0.5 | 0.821 ± 0.004 | 0.796 ± 0.008 | 0.801 ± 0.007 | 0.798 ± 0.004 | 0.819 ± 0.004 | 0.897 ± 0.003 |
| W2 | Fusion CLIP concat + mlp | 0.5 | 0.832 ± 0.006 | 0.833 ± 0.008 | 0.776 ± 0.013 | 0.803 ± 0.008 | 0.829 ± 0.006 | 0.908 ± 0.005 |
| W2 | Fusion CLIP v,t,v*t,|v-t| + linear | 0.5 | 0.836 ± 0.005 | 0.804 ± 0.010 | 0.831 ± 0.005 | 0.817 ± 0.004 | 0.834 ± 0.005 | 0.912 ± 0.005 |
| W2 | Fusion CLIP v,t,v*t,|v-t| + mlp | 0.5 | 0.844 ± 0.002 | 0.842 ± 0.005 | 0.795 ± 0.005 | 0.818 ± 0.002 | 0.840 ± 0.002 | 0.918 ± 0.003 |
| W2 | Fusion CLIP+SigLIP + linear | 0.5 | 0.839 ± 0.002 | 0.822 ± 0.004 | 0.811 ± 0.003 | 0.817 ± 0.002 | 0.837 ± 0.002 | 0.913 ± 0.002 |
| W2 | Fusion CLIP+SigLIP + mlp | 0.5 | 0.849 ± 0.004 | 0.855 ± 0.004 | 0.793 ± 0.008 | 0.823 ± 0.006 | 0.846 ± 0.005 | 0.922 ± 0.003 |
| W2 | Fusion all (CLIP v,t,inter + SigLIP v,t) + linear | 0.5 | 0.850 ± 0.004 | 0.830 ± 0.005 | 0.831 ± 0.006 | 0.831 ± 0.004 | 0.848 ± 0.004 | 0.924 ± 0.002 |
| W2 | Fusion all (CLIP v,t,inter + SigLIP v,t) + mlp | 0.5 | 0.858 ± 0.003 | 0.863 ± 0.007 | 0.807 ± 0.009 | 0.834 ± 0.004 | 0.855 ± 0.003 | 0.931 ± 0.003 |
| W2 | Fusion all (CLIP v,t,inter + SigLIP v,t) + mlp | val-tuned (seed val 400) | 0.857 ± 0.004 | 0.854 ± 0.010 | 0.817 ± 0.013 | 0.835 ± 0.005 | 0.855 ± 0.004 | 0.931 ± 0.003 |
| W3 | Fusion Qwen-3B scores only + mlp | 0.5 | 0.674 ± 0.002 | 0.651 ± 0.006 | 0.566 ± 0.021 | 0.605 ± 0.010 | 0.664 ± 0.004 | 0.743 ± 0.001 |
| W3 | Fusion Qwen-3B scores only + mlp | val-tuned (seed val 400) | 0.673 ± 0.006 | 0.627 ± 0.019 | 0.650 ± 0.063 | 0.637 ± 0.018 | 0.669 ± 0.004 | 0.743 ± 0.001 |
| W3 | Fusion all + Qwen-3B scores + mlp | 0.5 | 0.861 ± 0.002 | 0.865 ± 0.003 | 0.813 ± 0.003 | 0.838 ± 0.002 | 0.858 ± 0.002 | 0.934 ± 0.002 |
| W3 | Fusion all + Qwen-3B scores + mlp | val-tuned (seed val 400) | 0.860 ± 0.004 | 0.848 ± 0.024 | 0.834 ± 0.028 | 0.840 ± 0.003 | 0.857 ± 0.003 | 0.934 ± 0.002 |
| W3 | Fusion all + Qwen-3B scores + linear | 0.5 | 0.843 ± 0.018 | 0.821 ± 0.026 | 0.825 ± 0.012 | 0.823 ± 0.018 | 0.841 ± 0.018 | 0.921 ± 0.014 |
| W3 | Fusion all + Qwen-3B scores + linear | val-tuned (seed val 400) | 0.843 ± 0.019 | 0.819 ± 0.031 | 0.830 ± 0.014 | 0.824 ± 0.018 | 0.841 ± 0.018 | 0.921 ± 0.014 |
| W4 | Fusion Qwen-3B+7B scores only + mlp | 0.5 | 0.675 ± 0.002 | 0.646 ± 0.005 | 0.584 ± 0.018 | 0.613 ± 0.008 | 0.666 ± 0.003 | 0.747 ± 0.002 |
| W4 | Fusion Qwen-3B+7B scores only + mlp | val-tuned (seed val 400) | 0.673 ± 0.003 | 0.625 ± 0.022 | 0.658 ± 0.076 | 0.639 ± 0.025 | 0.669 ± 0.002 | 0.747 ± 0.002 |
| W4 | Fusion all + Qwen-3B + 7B scores + mlp | 0.5 | 0.860 ± 0.003 | 0.862 ± 0.003 | 0.813 ± 0.007 | 0.837 ± 0.003 | 0.857 ± 0.003 | 0.934 ± 0.003 |
| W4 | Fusion all + Qwen-3B + 7B scores + mlp | val-tuned (seed val 400) | 0.859 ± 0.003 | 0.864 ± 0.013 | 0.809 ± 0.023 | 0.835 ± 0.007 | 0.856 ± 0.004 | 0.934 ± 0.003 |
| W3 | Zero-shot Qwen2.5-VL-3B post_fake | 0.5 | 0.597 | 0.663 | 0.181 | 0.284 | 0.502 | 0.647 |
| W3 | Zero-shot Qwen2.5-VL-3B post_fake | tuned on Fakeddit train (4000) | 0.621 | 0.572 | 0.573 | 0.572 | 0.616 | 0.647 |
| W3 | Zero-shot Qwen2.5-VL-3B claim_true | 0.5 | 0.564 | 0.504 | 0.875 | 0.640 | 0.544 | 0.695 |
| W3 | Zero-shot Qwen2.5-VL-3B claim_true | tuned on Fakeddit train (4000) | 0.641 | 0.604 | 0.546 | 0.574 | 0.632 | 0.695 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_true | 0.5 | 0.560 | 0.501 | 0.931 | 0.652 | 0.527 | 0.679 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_true | tuned on Fakeddit train (4000) | 0.618 | 0.564 | 0.595 | 0.579 | 0.614 | 0.679 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_text | 0.5 | 0.475 | 0.455 | 0.947 | 0.614 | 0.395 | 0.632 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_text | tuned on Fakeddit train (4000) | 0.611 | 0.564 | 0.523 | 0.543 | 0.602 | 0.632 |
| W4 | Zero-shot Qwen2.5-7B-Instruct claim | 0.5 | 0.464 | 0.451 | 0.972 | 0.616 | 0.365 | 0.622 |
| W4 | Zero-shot Qwen2.5-7B-Instruct claim | tuned on Fakeddit train (4000) | 0.598 | 0.550 | 0.493 | 0.520 | 0.587 | 0.622 |
| W4 | Zero-shot Qwen2.5-7B-Instruct fact | 0.5 | 0.454 | 0.447 | 0.979 | 0.613 | 0.343 | 0.645 |
| W4 | Zero-shot Qwen2.5-7B-Instruct fact | tuned on Fakeddit train (4000) | 0.611 | 0.556 | 0.597 | 0.576 | 0.609 | 0.645 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit claim | 0.5 | 0.467 | 0.452 | 0.966 | 0.616 | 0.373 | 0.620 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit claim | tuned on Fakeddit train (4000) | 0.592 | 0.536 | 0.583 | 0.558 | 0.590 | 0.620 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit fact | 0.5 | 0.444 | 0.442 | 0.988 | 0.611 | 0.318 | 0.676 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit fact | tuned on Fakeddit train (4000) | 0.649 | 0.616 | 0.549 | 0.580 | 0.640 | 0.676 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit fact | 0.5 | 0.444 | 0.442 | 0.989 | 0.611 | 0.318 | 0.555 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit fact | test 5-fold CV tuned (no train scores) | 0.521 | 0.476 | 0.855 | 0.612 | 0.493 | 0.555 |
| W4 | Zero-shot Knowledge ens: VL-7B claim_text + 14B fact + 32B fact | 0.5 | 0.444 | 0.442 | 0.992 | 0.612 | 0.315 | 0.663 |
| W4 | Zero-shot Knowledge ens: VL-7B claim_text + 14B fact + 32B fact | test 5-fold CV tuned (no train scores) | 0.639 | 0.591 | 0.598 | 0.594 | 0.635 | 0.663 |
| W4 | Zero-shot Knowledge ens: all 4 text LLMs (7B/14B claim+fact) | 0.5 | 0.449 | 0.444 | 0.987 | 0.613 | 0.328 | 0.655 |
| W4 | Zero-shot Knowledge ens: all 4 text LLMs (7B/14B claim+fact) | tuned on Fakeddit train (4000) | 0.628 | 0.582 | 0.560 | 0.571 | 0.621 | 0.655 |
| W4 | Zero-shot Knowledge ens: all 7 (VL-3B true, VL-7B text/true, 4 text LLMs) | 0.5 | 0.454 | 0.447 | 0.989 | 0.616 | 0.336 | 0.670 |
| W4 | Zero-shot Knowledge ens: all 7 (VL-3B true, VL-7B text/true, 4 text LLMs) | tuned on Fakeddit train (4000) | 0.633 | 0.579 | 0.627 | 0.602 | 0.631 | 0.670 |
| W4 | Zero-shot Knowledge ens: 14B fact + 32B fact | 0.5 | 0.443 | 0.442 | 0.992 | 0.612 | 0.315 | 0.669 |
| W4 | Zero-shot Knowledge ens: 14B fact + 32B fact | test 5-fold CV tuned (no train scores) | 0.646 | 0.601 | 0.595 | 0.598 | 0.641 | 0.669 |
| W3 | Late fusion all+MLP + VL-3B (post_fake, claim_true) [W3 best] | 0.5 | 0.866 ± 0.006 | 0.870 ± 0.010 | 0.819 ± 0.020 | 0.844 ± 0.008 | 0.863 ± 0.006 | 0.938 ± 0.003 |
| W3 | Late fusion all+MLP + VL-3B (post_fake, claim_true) [W3 best] | val-tuned (seed val 400) | 0.865 ± 0.005 | 0.858 ± 0.021 | 0.832 ± 0.026 | 0.844 ± 0.007 | 0.862 ± 0.005 | 0.938 ± 0.003 |
| W4 | Late fusion all+MLP + VL-3B + VL-7B (4 scores) | 0.5 | 0.866 ± 0.005 | 0.870 ± 0.010 | 0.820 ± 0.022 | 0.844 ± 0.008 | 0.863 ± 0.005 | 0.937 ± 0.003 |
| W4 | Late fusion all+MLP + VL-3B + VL-7B (4 scores) | val-tuned (seed val 400) | 0.867 ± 0.004 | 0.856 ± 0.009 | 0.841 ± 0.021 | 0.848 ± 0.007 | 0.865 ± 0.005 | 0.937 ± 0.003 |
| W4 | Late fusion all+MLP + VL-7B claim_text | 0.5 | 0.858 ± 0.004 | 0.865 ± 0.011 | 0.805 ± 0.016 | 0.833 ± 0.006 | 0.855 ± 0.004 | 0.932 ± 0.003 |
| W4 | Late fusion all+MLP + VL-7B claim_text | val-tuned (seed val 400) | 0.858 ± 0.004 | 0.852 ± 0.016 | 0.822 ± 0.012 | 0.837 ± 0.003 | 0.856 ± 0.004 | 0.932 ± 0.003 |
| W4 | Late fusion all+MLP + VL-3B claim_true + 4 text LLMs | 0.5 | 0.863 ± 0.005 | 0.866 ± 0.012 | 0.816 ± 0.021 | 0.840 ± 0.008 | 0.860 ± 0.005 | 0.936 ± 0.003 |
| W4 | Late fusion all+MLP + VL-3B claim_true + 4 text LLMs | val-tuned (seed val 400) | 0.862 ± 0.004 | 0.861 ± 0.021 | 0.821 ± 0.026 | 0.840 ± 0.006 | 0.859 ± 0.004 | 0.936 ± 0.003 |
| W4 | Untrained blend z(fusion) + 0.5x z(32B fact) | 0 (z-sum) | 0.817 ± 0.004 | 0.769 ± 0.007 | 0.837 ± 0.003 | 0.802 ± 0.003 | 0.816 ± 0.004 | 0.901 ± 0.003 |
| W4 | Untrained blend z(fusion) + 0.5x z(32B fact) | test 5-fold CV tuned | 0.829 ± 0.004 | 0.830 ± 0.021 | 0.774 ± 0.019 | 0.800 ± 0.002 | 0.826 ± 0.003 | 0.901 ± 0.003 |
| W4 | Untrained blend z(fusion) + 1.0x z(32B fact) | 0 (z-sum) | 0.758 ± 0.008 | 0.687 ± 0.010 | 0.832 ± 0.002 | 0.752 ± 0.007 | 0.758 ± 0.008 | 0.858 ± 0.002 |
| W4 | Untrained blend z(fusion) + 1.0x z(32B fact) | test 5-fold CV tuned | 0.816 ± 0.003 | 0.846 ± 0.006 | 0.715 ± 0.008 | 0.775 ± 0.005 | 0.810 ± 0.004 | 0.858 ± 0.002 |
| W4 | Untrained blend z(fusion) + 2.0x z(32B fact) | 0 (z-sum) | 0.630 ± 0.004 | 0.553 ± 0.004 | 0.850 ± 0.002 | 0.670 ± 0.003 | 0.624 ± 0.005 | 0.838 ± 0.001 |
| W4 | Untrained blend z(fusion) + 2.0x z(32B fact) | test 5-fold CV tuned | 0.814 ± 0.004 | 0.847 ± 0.010 | 0.708 ± 0.009 | 0.771 ± 0.005 | 0.808 ± 0.004 | 0.838 ± 0.001 |
| W4 | Untrained blend z(fusion) + 0.5x z(knowledge ens) | 0 (z-sum) | 0.824 ± 0.003 | 0.776 ± 0.006 | 0.848 ± 0.006 | 0.810 ± 0.003 | 0.823 ± 0.003 | 0.906 ± 0.003 |
| W4 | Untrained blend z(fusion) + 0.5x z(knowledge ens) | test 5-fold CV tuned | 0.837 ± 0.004 | 0.834 ± 0.016 | 0.788 ± 0.016 | 0.810 ± 0.003 | 0.833 ± 0.003 | 0.906 ± 0.003 |
| W4 | Untrained blend z(fusion) + 1.0x z(knowledge ens) | 0 (z-sum) | 0.772 ± 0.004 | 0.704 ± 0.005 | 0.836 ± 0.002 | 0.764 ± 0.004 | 0.772 ± 0.004 | 0.867 ± 0.003 |
| W4 | Untrained blend z(fusion) + 1.0x z(knowledge ens) | test 5-fold CV tuned | 0.815 ± 0.004 | 0.832 ± 0.011 | 0.730 ± 0.007 | 0.778 ± 0.003 | 0.810 ± 0.003 | 0.867 ± 0.003 |
| W4 | Untrained blend z(fusion) + 2.0x z(knowledge ens) | 0 (z-sum) | 0.691 ± 0.003 | 0.612 ± 0.002 | 0.824 ± 0.002 | 0.702 ± 0.002 | 0.690 ± 0.003 | 0.824 ± 0.002 |
| W4 | Untrained blend z(fusion) + 2.0x z(knowledge ens) | test 5-fold CV tuned | 0.792 ± 0.004 | 0.810 ± 0.012 | 0.693 ± 0.008 | 0.747 ± 0.003 | 0.785 ± 0.003 | 0.824 ± 0.002 |
| W4 | Domain router (20-shot Snopes domain examples): fusion vs knowledge ens | 0.5 | 0.859 | 0.863 | 0.809 | 0.835 | 0.856 | 0.934 |
| W4 | Domain router (20-shot Snopes domain examples): fusion vs knowledge ens | test 5-fold CV tuned | 0.857 | 0.845 | 0.829 | 0.837 | 0.855 | 0.934 |
| W4 | Domain router (cv5-shot Snopes domain examples): fusion vs knowledge ens | 0.5 | 0.858 | 0.861 | 0.809 | 0.834 | 0.855 | 0.932 |
| W4 | Domain router (cv5-shot Snopes domain examples): fusion vs knowledge ens | test 5-fold CV tuned | 0.856 | 0.849 | 0.821 | 0.835 | 0.854 | 0.932 |
| ref | Majority class (always real) | - | 0.558 | 0.000 | 0.000 | 0.000 | 0.358 | 0.500 |

### Snopes (412 posts, 70.9% fake, zero-shot transfer)

| Wk | Model | Threshold | Acc | Prec (fake) | Rec (fake) | F1 (fake) | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| W2 | Fusion all (CLIP v,t,inter + SigLIP v,t) + mlp | 0.5 | 0.532 ± 0.012 | 0.732 ± 0.010 | 0.536 ± 0.017 | 0.619 ± 0.012 | 0.506 ± 0.011 | 0.539 ± 0.008 |
| W2 | Fusion all (CLIP v,t,inter + SigLIP v,t) + mlp | Snopes 5-fold CV tuned | 0.621 ± 0.014 | 0.724 ± 0.006 | 0.753 ± 0.032 | 0.738 ± 0.015 | 0.526 ± 0.010 | 0.539 ± 0.008 |
| W3 | Fusion Qwen-3B scores only + mlp | 0.5 | 0.642 ± 0.014 | 0.823 ± 0.012 | 0.632 ± 0.037 | 0.714 ± 0.020 | 0.617 ± 0.008 | 0.692 ± 0.007 |
| W3 | Fusion Qwen-3B scores only + mlp | Snopes 5-fold CV tuned | 0.669 ± 0.007 | 0.787 ± 0.005 | 0.732 ± 0.010 | 0.758 ± 0.006 | 0.617 ± 0.007 | 0.692 ± 0.007 |
| W3 | Fusion all + Qwen-3B scores + mlp | 0.5 | 0.547 ± 0.010 | 0.744 ± 0.008 | 0.550 ± 0.023 | 0.632 ± 0.014 | 0.521 ± 0.008 | 0.552 ± 0.005 |
| W3 | Fusion all + Qwen-3B scores + mlp | Snopes 5-fold CV tuned | 0.639 ± 0.013 | 0.740 ± 0.007 | 0.756 ± 0.020 | 0.748 ± 0.012 | 0.556 ± 0.012 | 0.552 ± 0.005 |
| W3 | Fusion all + Qwen-3B scores + linear | 0.5 | 0.551 ± 0.018 | 0.738 ± 0.008 | 0.569 ± 0.046 | 0.642 ± 0.029 | 0.519 ± 0.010 | 0.549 ± 0.006 |
| W3 | Fusion all + Qwen-3B scores + linear | Snopes 5-fold CV tuned | 0.640 ± 0.006 | 0.729 ± 0.011 | 0.784 ± 0.020 | 0.755 ± 0.005 | 0.537 ± 0.021 | 0.549 ± 0.006 |
| W4 | Fusion Qwen-3B+7B scores only + mlp | 0.5 | 0.568 ± 0.068 | 0.770 ± 0.035 | 0.553 ± 0.091 | 0.642 ± 0.074 | 0.547 ± 0.060 | 0.615 ± 0.044 |
| W4 | Fusion Qwen-3B+7B scores only + mlp | Snopes 5-fold CV tuned | 0.676 ± 0.009 | 0.760 ± 0.025 | 0.798 ± 0.068 | 0.777 ± 0.020 | 0.586 ± 0.033 | 0.615 ± 0.044 |
| W4 | Fusion all + Qwen-3B + 7B scores + mlp | 0.5 | 0.553 ± 0.040 | 0.752 ± 0.009 | 0.551 ± 0.075 | 0.634 ± 0.056 | 0.528 ± 0.029 | 0.568 ± 0.006 |
| W4 | Fusion all + Qwen-3B + 7B scores + mlp | Snopes 5-fold CV tuned | 0.654 ± 0.018 | 0.747 ± 0.004 | 0.773 ± 0.035 | 0.760 ± 0.017 | 0.570 ± 0.010 | 0.568 ± 0.006 |
| W3 | Zero-shot Qwen2.5-VL-3B post_fake | 0.5 | 0.483 | 0.826 | 0.342 | 0.484 | 0.483 | 0.647 |
| W3 | Zero-shot Qwen2.5-VL-3B post_fake | Snopes 5-fold CV tuned | 0.629 | 0.755 | 0.705 | 0.729 | 0.569 | 0.647 |
| W3 | Zero-shot Qwen2.5-VL-3B claim_true | 0.5 | 0.706 | 0.754 | 0.870 | 0.808 | 0.594 | 0.696 |
| W3 | Zero-shot Qwen2.5-VL-3B claim_true | Snopes 5-fold CV tuned | 0.626 | 0.797 | 0.634 | 0.706 | 0.596 | 0.696 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_text | 0.5 | 0.718 | 0.762 | 0.877 | 0.815 | 0.612 | 0.691 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_text | Snopes 5-fold CV tuned | 0.675 | 0.767 | 0.777 | 0.772 | 0.602 | 0.691 |
| W4 | Zero-shot Qwen2.5-VL-3B factcheck | 0.5 | 0.672 | 0.733 | 0.846 | 0.785 | 0.547 | 0.668 |
| W4 | Zero-shot Qwen2.5-VL-3B factcheck | Snopes 5-fold CV tuned | 0.646 | 0.790 | 0.682 | 0.732 | 0.605 | 0.668 |
| W4 | Zero-shot Qwen2.5-VL-3B img_support | 0.5 | 0.694 | 0.715 | 0.945 | 0.814 | 0.476 | 0.543 |
| W4 | Zero-shot Qwen2.5-VL-3B img_support | Snopes 5-fold CV tuned | 0.621 | 0.739 | 0.719 | 0.729 | 0.550 | 0.543 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_false | 0.5 | 0.391 | 0.626 | 0.349 | 0.448 | 0.384 | 0.395 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_false | Snopes 5-fold CV tuned | 0.587 | 0.691 | 0.757 | 0.722 | 0.460 | 0.395 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_false_text | 0.5 | 0.282 | 0.479 | 0.158 | 0.237 | 0.279 | 0.337 |
| W4 | Zero-shot Qwen2.5-VL-3B claim_false_text | Snopes 5-fold CV tuned | 0.609 | 0.681 | 0.842 | 0.753 | 0.406 | 0.337 |
| W4 | Zero-shot Qwen2.5-VL-7B post_fake | 0.5 | 0.340 | 0.833 | 0.086 | 0.155 | 0.307 | 0.569 |
| W4 | Zero-shot Qwen2.5-VL-7B post_fake | Snopes 5-fold CV tuned | 0.648 | 0.739 | 0.777 | 0.758 | 0.557 | 0.569 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_true | 0.5 | 0.699 | 0.737 | 0.894 | 0.808 | 0.556 | 0.670 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_true | Snopes 5-fold CV tuned | 0.667 | 0.778 | 0.743 | 0.760 | 0.609 | 0.670 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_text | 0.5 | 0.714 | 0.730 | 0.945 | 0.824 | 0.529 | 0.748 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_text | Snopes 5-fold CV tuned | 0.699 | 0.823 | 0.733 | 0.775 | 0.660 | 0.748 |
| W4 | Zero-shot Qwen2.5-VL-7B factcheck | 0.5 | 0.701 | 0.735 | 0.904 | 0.811 | 0.550 | 0.676 |
| W4 | Zero-shot Qwen2.5-VL-7B factcheck | Snopes 5-fold CV tuned | 0.665 | 0.773 | 0.747 | 0.760 | 0.604 | 0.676 |
| W4 | Zero-shot Qwen2.5-VL-7B img_support | 0.5 | 0.721 | 0.724 | 0.979 | 0.833 | 0.497 | 0.627 |
| W4 | Zero-shot Qwen2.5-VL-7B img_support | Snopes 5-fold CV tuned | 0.631 | 0.761 | 0.699 | 0.729 | 0.576 | 0.627 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_false | 0.5 | 0.430 | 0.757 | 0.288 | 0.417 | 0.429 | 0.529 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_false | Snopes 5-fold CV tuned | 0.536 | 0.737 | 0.538 | 0.622 | 0.512 | 0.529 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_false_text | 0.5 | 0.354 | 0.703 | 0.154 | 0.253 | 0.342 | 0.436 |
| W4 | Zero-shot Qwen2.5-VL-7B claim_false_text | Snopes 5-fold CV tuned | 0.456 | 0.644 | 0.521 | 0.576 | 0.410 | 0.436 |
| W4 | Zero-shot Qwen2.5-7B-Instruct claim | 0.5 | 0.718 | 0.739 | 0.932 | 0.824 | 0.558 | 0.732 |
| W4 | Zero-shot Qwen2.5-7B-Instruct claim | Snopes 5-fold CV tuned | 0.701 | 0.816 | 0.747 | 0.780 | 0.658 | 0.732 |
| W4 | Zero-shot Qwen2.5-7B-Instruct fact | 0.5 | 0.701 | 0.729 | 0.921 | 0.814 | 0.530 | 0.713 |
| W4 | Zero-shot Qwen2.5-7B-Instruct fact | Snopes 5-fold CV tuned | 0.697 | 0.797 | 0.767 | 0.782 | 0.642 | 0.713 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit claim | 0.5 | 0.714 | 0.731 | 0.942 | 0.823 | 0.533 | 0.739 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit claim | Snopes 5-fold CV tuned | 0.692 | 0.829 | 0.712 | 0.766 | 0.657 | 0.739 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit fact | 0.5 | 0.711 | 0.715 | 0.986 | 0.829 | 0.453 | 0.757 |
| W4 | Zero-shot Qwen2.5-14B-Instruct 4bit fact | Snopes 5-fold CV tuned | 0.699 | 0.816 | 0.743 | 0.778 | 0.656 | 0.757 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit claim | 0.5 | 0.726 | 0.744 | 0.935 | 0.829 | 0.572 | 0.776 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit claim | Snopes 5-fold CV tuned | 0.723 | 0.835 | 0.760 | 0.796 | 0.684 | 0.776 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit fact | 0.5 | 0.716 | 0.720 | 0.979 | 0.830 | 0.482 | 0.793 |
| W4 | Zero-shot Qwen2.5-32B-Instruct 4bit fact | Snopes 5-fold CV tuned | 0.748 | 0.853 | 0.777 | 0.814 | 0.711 | 0.793 |
| W4 | Zero-shot Knowledge ens: VL-7B claim_text + 14B fact + 32B fact | 0.5 | 0.716 | 0.718 | 0.986 | 0.831 | 0.469 | 0.795 |
| W4 | Zero-shot Knowledge ens: VL-7B claim_text + 14B fact + 32B fact | Snopes 5-fold CV tuned | 0.740 | 0.827 | 0.801 | 0.814 | 0.692 | 0.795 |
| W4 | Zero-shot Knowledge ens: all 4 text LLMs (7B/14B claim+fact) | 0.5 | 0.714 | 0.724 | 0.962 | 0.826 | 0.504 | 0.759 |
| W4 | Zero-shot Knowledge ens: all 4 text LLMs (7B/14B claim+fact) | Snopes 5-fold CV tuned | 0.682 | 0.834 | 0.688 | 0.754 | 0.652 | 0.759 |
| W4 | Zero-shot Knowledge ens: all 7 (VL-3B true, VL-7B text/true, 4 text LLMs) | 0.5 | 0.711 | 0.722 | 0.962 | 0.825 | 0.497 | 0.766 |
| W4 | Zero-shot Knowledge ens: all 7 (VL-3B true, VL-7B text/true, 4 text LLMs) | Snopes 5-fold CV tuned | 0.694 | 0.843 | 0.699 | 0.764 | 0.665 | 0.766 |
| W4 | Zero-shot Knowledge ens: 14B fact + 32B fact | 0.5 | 0.716 | 0.718 | 0.986 | 0.831 | 0.469 | 0.792 |
| W4 | Zero-shot Knowledge ens: 14B fact + 32B fact | Snopes 5-fold CV tuned | 0.733 | 0.850 | 0.757 | 0.801 | 0.698 | 0.792 |
| W4 | Zero-shot Knowledge ens: 32B claim + fact | 0.5 | 0.718 | 0.730 | 0.955 | 0.828 | 0.527 | 0.789 |
| W4 | Zero-shot Knowledge ens: 32B claim + fact | Snopes 5-fold CV tuned | 0.745 | 0.840 | 0.791 | 0.815 | 0.703 | 0.789 |
| W3 | Late fusion all+MLP + VL-3B (post_fake, claim_true) [W3 best] | 0.5 | 0.575 ± 0.014 | 0.770 ± 0.008 | 0.571 ± 0.030 | 0.656 ± 0.019 | 0.550 ± 0.010 | 0.596 ± 0.013 |
| W3 | Late fusion all+MLP + VL-3B (post_fake, claim_true) [W3 best] | Snopes 5-fold CV tuned | 0.657 ± 0.010 | 0.755 ± 0.007 | 0.764 ± 0.028 | 0.760 ± 0.012 | 0.581 ± 0.009 | 0.596 ± 0.013 |
| W4 | Late fusion all+MLP + VL-3B + VL-7B (4 scores) | 0.5 | 0.598 ± 0.031 | 0.777 ± 0.008 | 0.606 ± 0.057 | 0.680 ± 0.038 | 0.567 ± 0.022 | 0.600 ± 0.025 |
| W4 | Late fusion all+MLP + VL-3B + VL-7B (4 scores) | Snopes 5-fold CV tuned | 0.642 ± 0.031 | 0.758 ± 0.016 | 0.730 ± 0.078 | 0.742 ± 0.035 | 0.574 ± 0.015 | 0.600 ± 0.025 |
| W4 | Late fusion all+MLP + VL-7B claim_text | 0.5 | 0.574 ± 0.024 | 0.766 ± 0.010 | 0.575 ± 0.042 | 0.656 ± 0.029 | 0.548 ± 0.018 | 0.581 ± 0.019 |
| W4 | Late fusion all+MLP + VL-7B claim_text | Snopes 5-fold CV tuned | 0.641 ± 0.018 | 0.749 ± 0.017 | 0.742 ± 0.019 | 0.746 ± 0.012 | 0.567 ± 0.026 | 0.581 ± 0.019 |
| W4 | Late fusion all+MLP + VL-3B claim_true + 4 text LLMs | 0.5 | 0.574 ± 0.020 | 0.773 ± 0.005 | 0.564 ± 0.034 | 0.652 ± 0.024 | 0.551 ± 0.015 | 0.601 ± 0.017 |
| W4 | Late fusion all+MLP + VL-3B claim_true + 4 text LLMs | Snopes 5-fold CV tuned | 0.664 ± 0.027 | 0.760 ± 0.009 | 0.767 ± 0.052 | 0.763 ± 0.026 | 0.589 ± 0.018 | 0.601 ± 0.017 |
| W4 | Untrained blend z(fusion) + 0.5x z(32B fact) | 0 (z-sum) | 0.607 ± 0.004 | 0.806 ± 0.008 | 0.588 ± 0.009 | 0.680 ± 0.005 | 0.586 ± 0.005 | 0.651 ± 0.006 |
| W4 | Untrained blend z(fusion) + 0.5x z(32B fact) | Snopes 5-fold CV tuned | 0.683 ± 0.017 | 0.788 ± 0.019 | 0.758 ± 0.055 | 0.771 ± 0.021 | 0.623 ± 0.012 | 0.651 ± 0.006 |
| W4 | Untrained blend z(fusion) + 1.0x z(32B fact) | 0 (z-sum) | 0.663 ± 0.013 | 0.837 ± 0.011 | 0.652 ± 0.012 | 0.733 ± 0.011 | 0.638 ± 0.014 | 0.707 ± 0.007 |
| W4 | Untrained blend z(fusion) + 1.0x z(32B fact) | Snopes 5-fold CV tuned | 0.702 ± 0.012 | 0.817 ± 0.014 | 0.748 ± 0.036 | 0.780 ± 0.015 | 0.658 ± 0.008 | 0.707 ± 0.007 |
| W4 | Untrained blend z(fusion) + 2.0x z(32B fact) | 0 (z-sum) | 0.697 ± 0.011 | 0.848 ± 0.005 | 0.697 ± 0.015 | 0.765 ± 0.010 | 0.669 ± 0.010 | 0.752 ± 0.005 |
| W4 | Untrained blend z(fusion) + 2.0x z(32B fact) | Snopes 5-fold CV tuned | 0.726 ± 0.011 | 0.827 ± 0.011 | 0.776 ± 0.022 | 0.801 ± 0.010 | 0.682 ± 0.011 | 0.752 ± 0.005 |
| W4 | Untrained blend z(fusion) + 0.5x z(knowledge ens) | 0 (z-sum) | 0.611 ± 0.004 | 0.803 ± 0.005 | 0.598 ± 0.008 | 0.685 ± 0.005 | 0.588 ± 0.004 | 0.650 ± 0.007 |
| W4 | Untrained blend z(fusion) + 0.5x z(knowledge ens) | Snopes 5-fold CV tuned | 0.680 ± 0.010 | 0.786 ± 0.010 | 0.754 ± 0.023 | 0.769 ± 0.010 | 0.622 ± 0.011 | 0.650 ± 0.007 |
| W4 | Untrained blend z(fusion) + 1.0x z(knowledge ens) | 0 (z-sum) | 0.667 ± 0.005 | 0.836 ± 0.007 | 0.660 ± 0.006 | 0.737 ± 0.004 | 0.641 ± 0.006 | 0.709 ± 0.007 |
| W4 | Untrained blend z(fusion) + 1.0x z(knowledge ens) | Snopes 5-fold CV tuned | 0.713 ± 0.012 | 0.807 ± 0.009 | 0.782 ± 0.026 | 0.794 ± 0.011 | 0.659 ± 0.010 | 0.709 ± 0.007 |
| W4 | Untrained blend z(fusion) + 2.0x z(knowledge ens) | 0 (z-sum) | 0.706 ± 0.004 | 0.852 ± 0.004 | 0.708 ± 0.007 | 0.773 ± 0.004 | 0.677 ± 0.004 | 0.757 ± 0.005 |
| W4 | Untrained blend z(fusion) + 2.0x z(knowledge ens) | Snopes 5-fold CV tuned | 0.725 ± 0.008 | 0.833 ± 0.008 | 0.765 ± 0.005 | 0.798 ± 0.005 | 0.684 ± 0.010 | 0.757 ± 0.005 |
| W4 | Domain router (20-shot Snopes domain examples): fusion vs knowledge ens | 0.5 | 0.709 | 0.728 | 0.942 | 0.821 | 0.521 | 0.774 |
| W4 | Domain router (20-shot Snopes domain examples): fusion vs knowledge ens | Snopes 5-fold CV tuned | 0.731 | 0.858 | 0.743 | 0.796 | 0.699 | 0.774 |
| W4 | Domain router (20-shot Snopes domain examples): fusion vs knowledge ens + per-branch calibrated thr | fusion 0.5 / LLM branch CV-tuned | 0.745 | 0.833 | 0.801 | 0.817 | 0.699 | 0.774 |
| W4 | Domain router (cv5-shot Snopes domain examples): fusion vs knowledge ens | 0.5 | 0.716 | 0.719 | 0.983 | 0.831 | 0.475 | 0.790 |
| W4 | Domain router (cv5-shot Snopes domain examples): fusion vs knowledge ens | Snopes 5-fold CV tuned | 0.733 | 0.827 | 0.788 | 0.807 | 0.687 | 0.790 |
| W4 | Domain router (cv5-shot Snopes domain examples): fusion vs knowledge ens + per-branch calibrated thr | fusion 0.5 / LLM branch CV-tuned | 0.748 | 0.829 | 0.812 | 0.820 | 0.699 | 0.790 |
| ref | Majority class (always fake) | - | 0.709 | 0.709 | 1.000 | 0.830 | 0.415 | 0.500 |
