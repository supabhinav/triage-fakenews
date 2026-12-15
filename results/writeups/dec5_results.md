# Dec 5 2026 experiments (scaling, robustness, XAI, efficiency, distillation, calibration)
Status: COMPLETE (2026-12-05 ~4:30 PM UTC; GPU session stopped). Kaggle account A notebook, results in /kaggle/working/results.
Metrics: Fakeddit test = 4210 posts; P/R/F1 are fake-class at t=0.5.

## 1. Training-set scaling (Fakeddit; extra posts from the full Fakeddit train TSV, same 42.7% fake ratio; val/test fixed)
FINAL (scale_analysis.py -> results/scaling_table.csv, scaling_curve.png). N=3600 rows reuse the 4k-regime runs (same recipe). Stack = per-seed LR on val logits.
| model | N | seeds | Acc | P | R | F1 | AUC | Snopes AUC | MediaEval AUC |
|---|---|---|---|---|---|---|---|---|---|
| Frozen fusion (all+MLP) | 1,000 | 5 | .835 | .831 | .788 | .809 | .910 | .552 | .599 |
| Frozen fusion (all+MLP) | 2,000 | 5 | .848 | .847 | .802 | .824 | .924 | .537 | .653 |
| Frozen fusion (all+MLP) | 3,600 | 5 | .859 | .863 | .809 | .835 | .932 | .536 | .662 |
| Frozen fusion (all+MLP) | 10,000 | 5 | .871 | .868 | .837 | .852 | .940 | .515 | .690 |
| Frozen fusion (all+MLP) | 20,000 | 5 | .875 | .878 | .834 | .855 | .944 | .538 | .625 |
| CLIP B/32 LoRA (paper method) | 1,000 | 3 | .822 | .825 | .757 | .789 | .894 | .570 | .619 |
| CLIP B/32 LoRA (paper method) | 2,000 | 3 | .834 | .836 | .778 | .806 | .904 | .561 | .607 |
| CLIP B/32 LoRA (paper method) | 3,600 | 5 | .842 | .842 | .793 | .816 | .911 | .546 | .663 |
| CLIP B/32 LoRA (paper method) | 10,000 | 3 | .853 | .843 | .819 | .831 | .922 | .516 | .593 |
| CLIP B/32 LoRA (paper method) | 20,000 | 3 | .863 | .858 | .826 | .842 | .929 | .502 | .568 |
| CLIP-L/14-336 LoRA | 1,000 | 2 | .833 | .828 | .787 | .807 | .909 | .612 | .714 |
| CLIP-L/14-336 LoRA | 2,000 | 2 | .846 | .830 | .819 | .825 | .921 | .615 | .695 |
| CLIP-L/14-336 LoRA | 3,600 | 2 | .863 | .866 | .817 | .841 | .932 | .602 | .673 |
| CLIP-L/14-336 LoRA | 10,000 | 2 | .865 | .886 | .797 | .839 | .935 | .602 | .679 |
| CLIP-L/14-336 LoRA | 20,000 | 2 | .879 | .884 | .835 | .859 | .943 | .566 | .614 |
| DeBERTa-v3-large | 1,000 | 2 | .784 | .771 | .727 | .749 | .842 | .566 | .480 |
| DeBERTa-v3-large | 2,000 | 2 | .811 | .819 | .738 | .775 | .877 | .606 | .513 |
| DeBERTa-v3-large | 3,600 | 2 | .819 | .820 | .758 | .788 | .892 | .552 | .498 |
| DeBERTa-v3-large | 10,000 | 2 | .831 | .838 | .767 | .801 | .905 | .596 | .509 |
| DeBERTa-v3-large | 20,000 | 2 | .832 | .838 | .770 | .803 | .908 | .616 | .498 |
| Stack (fusion+CLIP-L+DeBERTa+Qwen-3B) | 1,000 | 2 | .869 | .867 | .832 | .849 | .937 | .665 | .650 |
| Stack (fusion+CLIP-L+DeBERTa+Qwen-3B) | 2,000 | 2 | .880 | .879 | .844 | .861 | .945 | .653 | .667 |
| Stack (fusion+CLIP-L+DeBERTa+Qwen-3B) | 3,600 | 2 | .885 | .887 | .848 | .867 | .953 | .636 | .699 |
| Stack (fusion+CLIP-L+DeBERTa+Qwen-3B) | 10,000 | 2 | .892 | .896 | .854 | .875 | .955 | .623 | .708 |
| Stack (fusion+CLIP-L+DeBERTa+Qwen-3B) | 20,000 | 2 | .898 | .907 | .857 | .881 | .960 | .613 | .678 |

Key points:
- NEW BEST: stack trained on 20k = acc .898, P .907, R .857, F1 .881, AUC .960 (2 seeds, sd .002). At 4k it was .885/.887/.867/.953.
- Stack lead over the paper method (B/32 LoRA) shrinks only a little with data: +.047 acc at 1k, +.043 at 3.6k, +.035 at 20k.
- The stack at 1k (.869) already beats the paper method at 20k (.863): 20x data efficiency.
- CLIP-L LoRA alone reaches .879 at 20k (= the 4k-regime 6-model stack).
- DeBERTa (text only) plateaus at ~.83 from 10k.
- Cross-domain AUC does NOT improve with more Fakeddit data (Snopes .50-.62, MediaEval .50-.71; often falls).

## 2. Robustness (Fakeddit test 4210; cells = acc / fake-F1 / AUC; Stack = LR on fusion + B/32 + CLIP-L + SigLIP)
| condition | CLIP B/32 LoRA (paper, 5s) | CLIP-L LoRA (2s) | SigLIP LoRA (1s) | Frozen fusion (5s) | Stack (2s) |
|---|---|---|---|---|---|
| clean | 0.842 / 0.816 / 0.911 | 0.863 / 0.841 / 0.932 | 0.858 / 0.832 / 0.928 | 0.858 / 0.834 / 0.931 | 0.876 / 0.854 / 0.943 |
| img noise sd.1 | 0.791 / 0.789 / 0.893 | 0.736 / 0.758 / 0.901 | 0.712 / 0.743 / 0.892 | 0.763 / 0.777 / 0.911 | 0.770 / 0.784 / 0.924 |
| JPEG q15 | 0.812 / 0.802 / 0.898 | 0.842 / 0.829 / 0.920 | 0.835 / 0.822 / 0.915 | 0.833 / 0.820 / 0.918 | 0.850 / 0.839 / 0.933 |
| blur r3 | 0.811 / 0.795 / 0.886 | 0.799 / 0.799 / 0.907 | 0.811 / 0.805 / 0.908 | 0.811 / 0.806 / 0.909 | 0.828 / 0.823 / 0.924 |
| image swapped (mismatch) | 0.732 / 0.696 / 0.799 | 0.702 / 0.665 / 0.775 | 0.707 / 0.671 / 0.781 | 0.659 / 0.680 / 0.746 | 0.701 / 0.695 / 0.778 |
| image blank | 0.795 / 0.757 / 0.870 | 0.804 / 0.774 / 0.878 | 0.786 / 0.773 / 0.871 | 0.776 / 0.753 / 0.860 | 0.808 / 0.790 / 0.890 |
| text typos 20% | 0.814 / 0.797 / 0.896 | 0.836 / 0.820 / 0.917 | 0.827 / 0.812 / 0.912 | 0.831 / 0.817 / 0.913 | 0.849 / 0.835 / 0.929 |
| text 30% words dropped | 0.790 / 0.776 / 0.880 | 0.815 / 0.802 / 0.904 | 0.819 / 0.803 / 0.904 | 0.806 / 0.795 / 0.898 | 0.826 / 0.815 / 0.915 |
| text blank | 0.636 / 0.687 / 0.815 | 0.708 / 0.730 / 0.856 | 0.764 / 0.750 / 0.856 | 0.704 / 0.715 / 0.829 | 0.683 / 0.715 / 0.857 |

Key points: every model loses most on mismatched images (acc .66-.73) and blank text; Stack has the best acc in 6/9 conditions and the best AUC in 8/9 (not image swap); paper's B/32 is most robust to Gaussian noise (high-res encoders drop .13-.15 acc, mostly through a shift to predicting fake: recall up to .94, precision down to .61-.67) while AUC stays .89-.92, so the drop is largely a calibration/threshold shift. SigLIP is the most text-robust (blank text .764). Full table: results/robustness_table.csv.

## 3. Efficiency (T4, fp16, bs 32; Qwen bs 1)
| model | total params (M) | trainable (M) | ms/post | peak GB | train min (3.6k) |
|---|---|---|---|---|---|
| CLIP B/32 + LoRA r16 (paper method) | 152.3 | 0.98 | 1.4 | 0.98 | 3.9 |
| CLIP ViT-L/14-336 + LoRA r16 | 430.1 | 2.16 | 34.8 | 2.39 | 35.8 |
| SigLIP-so400m + LoRA r16 | 881.9 | 3.98 | 72.0 | 3.42 | 37.3 |
| DeBERTa-v3-large (full FT) | 435.1 | 435.1 | 4.8 | 2.99 | (pending) |
| Qwen2.5-VL-3B zero-shot | 3754.6 | 0 | 207.8 | 9.62 | 0 |

## 4. Explainability (CLIP-L LoRA s0, 600 random test posts, acc .878)
- Grad-CAM (penultimate ViT block; first pass hooked the last block and gave all-zero maps, fixed): deletion test is NEGATIVE. Graying the top-20% CAM patches lowers confidence in the predicted class by .185, vs .226 for random 20% and .215 for the bottom-20% patches (Wilcoxon p<.001). So Grad-CAM maps are not faithful for this CLIP ViT; report as a limitation (consistent with known ViT Grad-CAM issues).
- Text gradient x input IS faithful: dropping the top-2 attributed words lowers confidence .096 vs .057 for 2 random words (p=2e-5).
- Modality Shapley (2-player, gray image / empty text baselines): image share of attribution .58 overall; .67 for real posts vs .46 for fake posts, so fake predictions lean more on text.
- Words pushing toward REAL: these, one, cat, out, some, just, dog, people. Toward FAKE: poster, see, looks, first, white (photoshop-battle style captions).
Files: results/xai_records.csv, xai_summary.json, xai_word_attr.csv, xai_examples.png.

## 5. LLM rationale distillation (CLIP-L LoRA student, 4k regime)
Qwen2.5-VL-3B wrote label-conditioned rationales (<=60 tokens) for the 4000 train posts (~39 min, T4). Student = CLIP-L/14-336 LoRA r16 + auxiliary MLP regressing the all-MiniLM-L6-v2 embedding of the rationale; loss BCE + 0.5*(1-cos). Rationales are only used in training (no inference cost). Control = identical recipe without the auxiliary loss (clipLme_lora).
| model | seed | Fakeddit acc | P | R | F1 | AUC | Snopes AUC | MediaEval AUC |
|---|---|---|---|---|---|---|---|---|
| control | 0 | .864 | | | .842 | .929 | .611 | .664 |
| control | 1 | .863 | | | .839 | .935 | .592 | .682 |
| distill | 0 | .863 | .865 | .817 | .840 | .931 | .624 | .634 |
| distill | 1 | .863 | .864 | .820 | .841 | .933 | .595 | .752 |
| control mean | | .863 | | | .841 | .932 | .602 | .673 |
| distill mean | | .863 | .865 | .819 | .841 | .932 | .610 | .693 |
Result: NULL on Fakeddit (identical acc/F1/AUC). Cross-domain AUC +.008 Snopes, +.020 MediaEval on average, but MediaEval is driven by one seed (.634 vs .752), so not significant with 2 seeds. Report as a negative/inconclusive result.

## 6. Calibration (ECE 15 bins / Brier / NLL; raw -> after temperature scaling fitted on Fakeddit val)
| model | Fakeddit ECE raw→TS | Fakeddit Brier raw | Snopes ECE raw→TS | MediaEval ECE raw→TS | T |
|---|---|---|---|---|---|
| CLIP B/32 LoRA (paper method) | .107 → .035 | .131 | .489 → .393 | .324 → .232 | 2.77 |
| CLIP-L/14-336 LoRA | .064 → .024 | .106 | .338 → .289 | .161 → .127 | 1.88 |
| SigLIP-so400m LoRA | .051 → .013 | .106 | .331 → .266 | .174 → .140 | 1.54 |
| Frozen fusion (all+MLP) | .061 → .024 | .109 | .328 → .291 | .341 → .291 | 1.67 |
| DeBERTa-v3-large | .123 → .050 | .152 | .642 → .513 | .348 → .253 | 2.05 |
| Rationale-distilled CLIP-L | .059 → .019 | .106 | .315 → .269 | .147 → .145 | 1.62 |
| Qwen2.5-VL-3B zero-shot | .257 → .131 | .295 | .101 → .151 | .196 → .143 | 5.98 |
| Late-fusion stack (fusion+CLIP-L+DeBERTa+Qwen3B) | .025 → .021 | .083 | .291 → .283 | .282 → .277 | 1.05 |
Key points: fine-tuned encoders are over-confident (T>1); the paper's B/32 recipe is the worst-calibrated vision model (ECE .107). The LR stack is already calibrated in-domain (ECE .025, T≈1) but all supervised models are badly over-confident out of domain (ECE .28-.64), and in-domain temperature scaling only partly fixes it. The zero-shot LLM is the best-calibrated model on Snopes (ECE .10). Distillation gives slightly better calibration than plain CLIP-L. Files: results/calibration_table.csv, reliability.png.
