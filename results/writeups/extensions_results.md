## Extensions: image–text consistency features, OCR, VLM captions, gated and disagreement-aware fusion (6 Dec 2026)
Status: COMPLETE (Kaggle account A notebook, GPU 1, 6 Dec 2026; CPU re-analysis 16:40 UTC). Code: kaggle/ext/. Raw digests: kaggle/ext/ext_compact_relayed.txt, ext_compact2_relayed.txt.
Metrics: Fakeddit test = 4,210 posts; P/R/F1 are fake-class at t = 0.5; Snopes n = 412; MediaEval = 627 English posts. Bootstrap = paired, 2,000 resamples of the test set on seed ensembles, one-sided p that the gain is ≤ 0.

### What was added
- **VLM captions**: Qwen2.5-VL-3B, one sentence per image ("what it shows; photo / drawing / meme / screenshot / edited"), greedy, ≤ 40 tokens (the first ~200 images used ≤ 48). All 8,725 images (Fakeddit 8,210, Snopes, MediaEval); mean 29.7 words.
- **OCR**: EasyOCR (English, confidence ≥ 0.4). Text was found in 25.5% of images.
- **23 consistency features per post**: image–text cosine from CLIP B/32, SigLIP-so400m and CLIP-L/14-336; image–caption and text–caption similarity (CLIP, mpnet); NLI caption→title (contradiction / entailment / neutral, DeBERTa-v3 NLI cross-encoder); OCR presence, length, confidence, box count and area; title–OCR similarity (CLIP, mpnet, Jaccard); NLI OCR→title; title length; CLIP-L (image·title − image·caption).
- **Fusion heads**: the week-2 all+MLP head (frozen CLIP B/32 v, t, inter + SigLIP v, t) with each block added. A **gated (ICG) head** has three branch encoders (visual + caption, textual + OCR, cross-modal + consistency) and a softmax gate computed from the consistency features only.
- **DeBERTa-v3-large** fine-tuned on title + "[SEP] Image: caption" and/or "[SEP] Text in image: OCR" (max length 192, micro-batch 8 × 2).
- **Disagreement-aware stacking**: the stacker also sees base-model disagreement (std, range, mean pairwise gap, entropy of the mean, vote split, Qwen-vs-rest gap, CLIP-L-vs-DeBERTa gap, image-only-vs-text-only gap). Three variants: DA-feat (LR on logits + disagreement), DA-int (LR with logit × disagreement interactions, so the weights vary with disagreement) and DA-gate (softmax gate over base models conditioned on disagreement).

### A. Fusion heads (5 seeds, Fakeddit test; zero-shot Snopes / MediaEval AUC)
| head | acc | P | R | F1 | AUC | Snopes AUC | ME AUC | Δacc vs ref (p) | ΔAUC vs ref (p) |
|---|---|---|---|---|---|---|---|---|---|
| all+MLP reference (re-run) | .855 | .860 | .803 | .831 | .930 | .539 | .659 | | |
| **+ consistency features** | **.863** | **.867** | **.814** | **.840** | **.935** | .545 | .665 | +.003 (.10) | **+.003 (<.001)** |
| + Qwen-VL caption | .854 | .860 | .801 | .829 | .928 | .539 | .637 | +.001 (.41) | −.003 |
| + OCR text | .852 | .857 | .799 | .827 | .926 | .546 | .648 | −.004 | −.004 |
| + caption + OCR | .851 | .857 | .795 | .825 | .924 | .545 | .627 | −.007 | −.006 |
| + caption + consistency | .859 | .866 | .805 | .835 | .932 | .542 | .670 | +.004 (.13) | +.000 |
| + OCR + consistency | .857 | .864 | .802 | .832 | .929 | .546 | .636 | −.004 | −.002 |
| + caption + OCR + consistency (concat) | .854 | .864 | .794 | .827 | .927 | .550 | .640 | −.001 | −.004 |
| gated (ICG), same inputs | .854 | .858 | .803 | .830 | .928 | .539 | .637 | −.001 | −.002 |
| consistency features only (23-d) | .744 | .761 | .612 | .679 | .806 | **.574** | .446 | | |
| image only (CLIP + SigLIP v) | .788 | .805 | .688 | .741 | .859 | .526 | **.709** | | |
| text only (CLIP + SigLIP t) | .801 | .791 | .748 | .768 | .882 | .545 | .475 | | |
| text + caption (no image pixels) | .818 | .810 | .768 | .789 | .894 | .530 | .580 | +.018 vs text only (<.001) | +.010 (.002) |

Note: the Δ columns are bootstrap deltas between the 5-seed ensembles, so they are smaller than the differences between the per-seed means in the metric columns (seed ensembling already lifts the reference). Gated vs concat on the same inputs: acc +.000 (p = .52), AUC +.002 (p = .016). The learned gate is almost input-independent (visual .40 / textual .35 / cross .25 on every dataset, the same for real and fake posts).

### B. DeBERTa-v3-large with image content as text
| input | seeds | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|---|
| title only | 2 | .819 | .820 | .758 | .788 | .892 | .552 | .498 |
| title + caption | 3 | .850 | .873 | .773 | .819 | .913 | .600 | .528 |
| title + OCR | 3 | .822 | .853 | .723 | .782 | .891 | .580 | .554 |
| **title + caption + OCR** | 5 | **.856** | **.878** | .783 | **.827** | **.924** | **.627** | .502 |

vs title only (bootstrap): + caption acc +.034 / F1 +.038 / AUC +.031 (all p < .001); + OCR +.007 (p = .065); + caption + OCR +.037 / +.041 / +.037 (all p < .001). So a text-only model that reads a VLM caption gets within .007 of the frozen multimodal fusion head (.856 vs .863), and gains +.075 Snopes AUC.

### C. Late-fusion stacks vs the current best (per-seed LR on val logits; seeds 0–1, which are the seeds available for CLIP-L LoRA and DeBERTa in this notebook)
FULL = frozen fusion + CLIP-L/14-336 LoRA + DeBERTa + Qwen2.5-VL-3B. SigLIP LoRA is left out because only seed 0 exists in this notebook.
| stack | acc | P | R | F1 | AUC | Snopes AUC | Δacc (p) | ΔF1 (p) | ΔAUC (p) |
|---|---|---|---|---|---|---|---|---|---|
| FULL (current best) | .886 | .889 | .847 | .867 | .953 | .637 | | | |
| FULL minus Qwen | .878 | .886 | .830 | .857 | .947 | .567 | −.012 | −.016 | −.006 |
| FULL + consistency-only head | .890 | .892 | **.854** | **.873** | **.955** | .639 | +.002 (.14) | +.003 (.12) | **+.002 (<.001)** |
| FULL, fusion → +consistency | .886 | .890 | .846 | .868 | .954 | .638 | +.001 (.36) | +.000 | +.001 (<.001) |
| FULL, fusion → +caption+consistency | .889 | .893 | .851 | .872 | .954 | .635 | +.002 (.20) | +.002 (.20) | +.001 (.06) |
| FULL, fusion → +caption+OCR+consistency | .888 | .893 | .849 | .870 | .953 | .640 | +.001 (.38) | +.001 | +.000 |
| FULL, fusion → gated ICG | .890 | .895 | .850 | .872 | .954 | .632 | −.000 | −.001 | +.001 (.03) |
| FULL + DeBERTa(title+caption+OCR) | .887 | .890 | .849 | .869 | .954 | .643 | +.002 (.17) | +.002 | +.001 (<.001) |
| FULL, DeBERTa → DeBERTa(title+caption+OCR) | .886 | .891 | .845 | .868 | .953 | .643 | +.000 | −.000 | +.001 (.06) |
| **FULL+EXT** (fusion → ext_full, + DeBERTa cap+OCR) | **.890** | **.898** | .847 | .872 | .954 | **.645** | **+.004 (.073)** | +.004 (.11) | **+.001 (.018)** |
| FULL+EXT minus consistency | .888 | **.899** | .843 | .870 | .954 | .645 | +.003 (.13) | +.002 | +.001 (.02) |
| FULL+EXT minus caption | .886 | .889 | .850 | .869 | .953 | .635 | −.001 | −.001 | +.000 |
| FULL+EXT minus OCR | .889 | .895 | .850 | .872 | **.955** | .637 | +.003 (.09) | +.003 (.10) | +.002 (.002) |
| FULL+EXT (gated) | .890 | **.899** | .846 | .872 | **.955** | .638 | +.003 (.13) | +.002 | +.002 (<.001) |

MediaEval (stack = fusion + CLIP-L + Qwen; 2 seeds): AUC .712 → .694 with ext_full, .695 with the gated head, and .682 adding DeBERTa(caption+OCR). The extensions do not transfer to tweets.

### D. Disagreement-aware stacking (seeds 0–1)
| base set | stacker | acc | P | R | F1 | AUC | Snopes AUC |
|---|---|---|---|---|---|---|---|
| FULL | LR (plain) | .886 | .889 | .847 | .867 | .953 | .637 |
| | DA-feat | .884 | .886 | .848 | .866 | .952 | .627 |
| | DA-int | .880 | .879 | .846 | .862 | .947 | .617 |
| | DA-gate | .885 | .886 | .848 | .867 | .952 | .634 |
| FULL + image-only + text-only heads | LR | .887 | .890 | .849 | .869 | .954 | .636 |
| | DA-gate | .883 | .879 | .851 | .865 | .951 | .633 (F1 vs LR on seed-ensemble +.005, p = .044) |
| FULL+EXT (fusion → +consistency, + DeBERTa cap+OCR) | LR | .888 | .893 | .848 | .870 | .955 | .644 |
| | DA-gate | .888 | .888 | .854 | .871 | .954 | .638 |
MediaEval stack: LR .710 AUC, DA-feat .688, DA-int .678, DA-gate .713.

Accuracy by disagreement tercile (std of base-model probabilities; FULL; 1,403 posts each):
| tercile | fake share | LR | DA-feat | DA-int | DA-gate |
|---|---|---|---|---|---|
| low | .67 | .953 | .954 | .954 | .954 |
| mid | .35 | .880 | .883 | .883 | .881 |
| high | .30 | .838 | .830 | .818 | .833 |
DA-gate mean weight per model, low → high disagreement: fusion .81 → 1.26, CLIP-L 1.61 → .66, DeBERTa .72 → 1.01, Qwen .86 → 1.06 (the same pattern in all four sets).

### E. Which consistency signals carry information (single-feature AUC for "fake"; < .5 means lower value = more fake)
| feature | Fakeddit | Snopes | MediaEval |
|---|---|---|---|
| CLIP B/32 image·title | .326 | .537 | .499 |
| SigLIP image·title | .325 | .541 | .601 |
| CLIP-L image·title | .348 | .510 | .571 |
| CLIP-L image·title − image·caption | .338 | .422 | .454 |
| mpnet title·caption | .373 | .531 | .580 |
| CLIP title·caption | .506 | .566 | .651 |
| NLI caption→title contradiction | .546 | .503 | .554 |
| text in image (has OCR) | .556 | .526 | .456 |
| title·OCR similarity (CLIP) | .573 | .537 | .468 |
| title length | .415 | .442 | .426 |
On Fakeddit, low image–title agreement is the single strongest consistency cue (AUC .65–.68 once inverted). On Snopes and MediaEval the same cues are near chance or flip sign: a mismatch cue learned on Reddit does not transfer.

### Key findings (for the paper)
1. **Consistency features help in-domain.** +.008 acc / +.009 F1 / +.005 AUC on the frozen fusion head (AUC p < .001). In the full stack the gain shrinks to +.002 AUC (p < .001) with accuracy n.s.; the stronger encoders already capture most of it.
2. **Captions and OCR add nothing once the image encoders are in,** and slightly hurt the fusion head. But a **caption is a good substitute for the pixels**: text + caption beats text only by +.018 acc (p < .001), and DeBERTa + caption + OCR jumps from .819 to .856 acc and from .552 to .627 Snopes AUC.
3. **Best stack:** FULL+EXT reaches .890 acc, P .898, F1 .872, AUC .954, Snopes AUC .645. That is +.004 acc (p = .07) and +.001 AUC (p = .02) over the current best: a small, consistent gain, not a new headline.
4. **The inconsistency-gated head (ICG) does not beat concatenation** (acc +.000). Its gate stays almost constant, a clear negative result for the plan's proposed method B.
5. **Disagreement-aware fusion gives no accuracy gain** (all variants within ±.004; interactions overfit the 400-post val set). But disagreement is a strong reliability signal: accuracy is .953 / .880 / .838 from low to high disagreement. This supports selective prediction / human review and is picked up by the trust-aware routing thread.
6. **No cross-domain benefit:** MediaEval AUC drops (.712 → .694), and the Snopes gains are small (+.008 stack AUC).

Caveats: stack rows use 2 seeds (CLIP-L LoRA and DeBERTa probabilities exist only for seeds 0–1 in this notebook), while fusion-head rows use 5. The DeBERTa title-only baseline here is the 3.6k scaling-curve run (2 seeds). Captions for the first ~200 images used max 48 tokens and the rest 40.
