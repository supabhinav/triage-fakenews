# Dec 8 2026 round: pushing past 90.8% + paper pending results (Kaggle account B, 2x T4)

Scripts: `kaggle/qvl2/` (qvl_lora.py with QVL_TAG/QVL_DMAP/QVL_XD/QVL_TRIDS/QVL_XSC, go_7b.sh, go_extra.sh, go_text.sh, go_rob.sh, noise_*.py, snopes_textlora.py, qvl_rob.py, round2_analysis.py).
Notebook: a Kaggle notebook (Files-only persistence; outputs in /kaggle/working/results).
Note: the 20k extra-post pool was rebuilt on account B from live image URLs (same filters, seed 2026; 16,400 posts), so it can differ slightly from account A's pool.

## 1. Qwen2.5-VL-7B LoRA, 4k training (seed 0)
Recipe = 3B recipe (LoRA r16/a32 on all LLM linears, Yes/No 2-way CE, bs4 x acc4, lr 1e-4 cosine, 2 epochs, 256x28x28 px), fp16 split over 2 T4s. 40.4M trainable params.

| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| QVL-7B LoRA 4k s0 | .893 | .898 | .857 | .877 | .954 | .678 | .664 |
| QVL-3B LoRA 4k (4-seed mean, Dec 7) | .878 | .881 | .837 | .859 | .947 | .635 | .643 |
| 4k stack FULL + QVL-3B (Dec 7 best 4k) | .898 | .900 | .865 | .882 | .960 | .638 | - |

Val: epoch 1 .8725 / .9446, epoch 2 .890 / .949. Zero-shot 7B val .603 / .647. Train 126 min, 4.1 s/step; inference 0.307 s/post on 2x T4.

## 2. Qwen2.5-VL-7B LoRA, 10k training subset (seeds 0,1)
10k = 3.6k seed-0 train + 6.4k from the rebuilt 20k pool; 1 epoch (2500 steps, bs4 x acc4), eval every 1250 steps. Train 191 min (4.5 s/step).

| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| QVL-7B LoRA 10k s0 | .896 | .906 | .852 | .878 | .960 | .609 | .575 |
| QVL-7B LoRA 10k s1 | .893 | .897 | .858 | .877 | .960 | .641 | .679 |
| **QVL-7B LoRA 10k, 2-seed mean** | **.895** | **.901** | **.855** | **.878** | **.960** | .625 | .627 |
| QVL-7B LoRA 4k s0 | .893 | .898 | .857 | .877 | .954 | .678 | .664 |
| QVL-3B LoRA 20k (2-seed mean, Dec 7) | .886 | .890 | - | - | .956 | .59 | - |
| 20k stack + QVL-3B(20k) (best system) | .908 | .918 | .870 | .893 | .966 | - | - |

Val s0: half-epoch .860 / .929, end .895 / .958. Val s1: .890 / .957, end .890 / .963. Best single model so far (alone it beats 3B trained on 2x more data). More in-domain data again hurts cross-domain transfer (Snopes .678 -> .609, ME .664 -> .575). Stacking with the 20k stack needs account A's outputs (planned after the Sat reset).

## Dec 10 (account D) — base 3B LoRA rerun (baseline for xd100 / clean runs)
| seed | acc | P | R | F1 | AUC | Snopes AUC | ME-EN AUC |
|---|---|---|---|---|---|---|---|
| s0 | .881 | .890 | .834 | .861 | .948 | .636 | .639 |
| s1 | .878 | .890 | .826 | .857 | .948 | .625 | .632 |
Matches the Dec 7 4-seed mean (.878 / AUC .947), so the pipeline reproduces.

## Dec 10 — Mixed-domain fine-tune (xd100: +100 Snopes +100 MediaEval-EN posts in training), seeds 0-1
Held-out Snopes n=312, ME-EN n=527 (training posts excluded); base = same-seed 3B LoRA on same subsets.
| seed | model | acc | P | R | F1 | AUC | Snopes AUC | Snopes acc | ME AUC | ME acc |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | xd100 | .882 | .895 | .831 | .862 | .945 | .712 | .721 | .882 | .824 |
| 0 | base | .881 | .890 | .834 | .861 | .948 | .644 | .484 | .642 | .579 |
| 1 | xd100 | .882 | .888 | .839 | .863 | .948 | .639 | .679 | .887 | .843 |
| 1 | base | .878 | .890 | .826 | .857 | .948 | .620 | .513 | .645 | .537 |
Bootstrap AUC diff: Snopes s0 +.069 (p=.001), s1 +.020 (p=.41); ME s0 +.239, s1 +.242 (p<.001).
CAVEAT: MediaEval posts cluster by event (shared images); random 100-post sampling may leak event-level cues -> need event-disjoint check before claiming.
xd100 seeds 2-3: s2 .881 acc/F1 .864/AUC .948, Snopes AUC .660 (acc .702), ME .895 (.839); s3 .871/.844/.946, Snopes .656 (.692), ME .797 (.744).
4-seed xd100 mean: acc .879, P .889, R .83, F1 .858, AUC .947; held-out Snopes AUC .667 (acc .699), ME-EN AUC .865 (acc .812).
Base (s0-1 mean, same subsets): acc .880, F1 .859, AUC .948; Snopes .632 (.498), ME .643 (.558). Full table: Kaggle results/xd_tables.md.

## Dec 10 — Noisy-label check (2-fold cross-fit, 3B LoRA, flag p(label)<0.1)
- seed 0: out-of-fold acc .857, flagged 182/3600 (5.1%): 112 fake-labelled, 70 real-labelled
- seed 1: out-of-fold acc .859, flagged 182/3600 (5.1%): 86 fake-labelled, 96 real-labelled
- Flags in Kaggle results/noise_flags.csv; clean retrain (flagged removed) s0|s1 running 12:51 UTC.

## Dec 10 — Clean retrain (flagged 5.1% removed), seeds 0-1  (NEGATIVE)
| seed | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| s0 | .873 | .887 | .817 | .851 | .938 | .612 | .699 |
| s1 | .871 | .856 | .852 | .854 | .938 | .617 | .694 |
vs base mean .880/.890/.830/.859/.948. Removing flagged posts hurts Fakeddit (-.008 acc, -.010 AUC): flagged posts are mostly hard-but-correct, not label noise. ME AUC +.05 (odd; small).

## Dec 10 — Leakage check of the xd100 MediaEval gain (results/xd_disjoint.md)
ME-EN held-out posts whose IMAGE was not in the seed's xd training posts:
- s0: xd .832 vs base .799 (n=146, 12 events); s1: xd .796 vs base .742 (n=118)
- s2 xd .744 (n=133); event-disjoint subsets tiny (s2: n=45, 4 events, AUC .818).
=> Most of the +.22 all-held-out ME gain is shared-image/event leakage; true transfer is ~+.03-.05. Queued proper event-disjoint training (qvl3b_xdev_lora: ME train posts from even-indexed events only, eval on odd events) for next session.

## Dec 12 (account A, go_sup.sh): 20k seed-2 components
| model (20k train) | acc | P | R | F1 | AUC | Snopes AUC | ME-EN AUC |
|---|---|---|---|---|---|---|---|
| CLIP-L LoRA s2 | .878 | .875 | .845 | .859 | .945 | .579 | .685 |
| CLIP-L LoRA s0 / s1 (ref) | .877 / .881 | .884 / .885 | .831 / .840 | .857 / .862 | .942 / .944 | | |
| DeBERTa-v3-large s2 | .845 | .846 | .795 | .820 | .914 | .573 | |
| DeBERTa s0 / s1 (ref) | .829 / .836 | .823 / .853 | .782 / .759 | .802 / .803 | .901 / .914 | | |

## Dec 12-13 (account A) results
### 20k stack, 3 seeds (0-2), Fakeddit test
| stack | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC |
|---|---|---|---|---|---|---|---|---|---|
| 20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot) | .900±.003 | .910 | .858 | .883 | .961 | .904 | .917 | .888 | .964 |
| **20k stack + QVL-LoRA(20k)** | **.906±.003** | **.914** | **.870** | **.891** | **.966** | **.910** | **.920** | **.895** | **.968** |
| 20k stack + QVL-LoRA(4k) | .905±.002 | .916 | .865 | .890 | .965 | .910 | .922 | .896 | .967 |
Bootstrap vs 20k stack: +QVL20k acc +.0054 p=.026, R +.0096 p=.024, F1 +.0067 p=.022, AUC +.0047 p<.001, McNemar p=.049.
QVL-LoRA 20k s2 alone: .886 / P .893 / R .842 / F1 .867 / AUC .955 (s0 .886, s1 .890).

### Event-disjoint mixed-domain run (qvl3b_xdev_lora; ME training posts from even-indexed events only)
| seed | subset | n | xd AUC | base AUC | xd acc | base acc |
|---|---|---|---|---|---|---|
| 0 | held-out posts | 527 | .742 | .613 | .641 | .546 |
| 0 | image-disjoint | 343 | .636 | .563 | .548 | .481 |
| 0 | event-disjoint | 311 | .663 | .606 | .534 | .466 |
| 1 | held-out posts | 527 | .752 | .620 | .562 | .488 |
| 1 | image-disjoint | 339 | .659 | .588 | .454 | .431 |
| 1 | event-disjoint | 315 | .640 | .591 | .438 | .413 |
Fakeddit unchanged (.880/.879 acc, AUC .944/.948). True cross-event transfer ~ +.05 AUC.

### Robustness (QVL-LoRA 4k, Fakeddit test acc; s0 / s1)
clean .881/.878; img_noise .863/.866; img_jpeg .877/.873; img_blur .848/.837; img_swap .625/.587; img_blank .793/.790; txt_typo .869/.867; txt_drop .804/.795; txt_blank .553/.593.

### Fusion heads (5 seeds, frozen CLIP B/32 + SigLIP)
| head | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| concat + MLP | .855 | .860 | .803 | .831 | .930 | .539 | .659 |
| concat + consistency | .863 | .867 | .814 | .840 | .935 | .545 | .665 |
| gated ICG | .854 | .858 | .803 | .830 | .928 | .539 | .637 |
| cross-attention | .850 | .859 | .793 | .824 | .925 | .542 | .637 |
| cross-attention + cons | .852 | .863 | .792 | .826 | .926 | .549 | .654 |
| bilinear (MFB) | .844 | .860 | .773 | .814 | .918 | .545 | .605 |
| bilinear (MFB) + cons | .847 | .859 | .782 | .819 | .920 | .554 | .585 |
Bootstrap vs concat: cross-attn acc -.003 (n.s.), bilinear acc -.016 (McNemar p=.003). In the 4k stack (seeds 0-3): FULL .887 -> swap in xattn .885 / bilinear .886; FULL+QVL .898 -> .896/.896. No gain.

### Snopes text LoRA (Qwen2.5-7B, title-only, 3 seeds)
5-fold CV: acc .748±.011, P .788, R .884, F1 .832, AUC .800±.023. k=100 few-shot: AUC .574 (predicts all fake). Zero-shot same prompt AUC .264 (inverted).
px512 deferred (only 9534 s left); relaunched Dec 13.

### px512: Qwen2.5-VL-3B LoRA trained on 20k at 512*28*28 px (Dec 13, account A; script qvl2/px512_stack.py)

| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| QVL 20k 256px s0 | .886 | .895 | .840 | .867 | .956 | .596 | .565 |
| QVL 20k 256px s1 | .890 | .903 | .840 | .871 | .955 | .592 | .556 |
| QVL 20k 512px s0 | .886 | .897 | .838 | .867 | .957 | .613 | .511 |
| QVL 20k 512px s1 | .885 | .899 | .834 | .865 | .955 | .610 | .434 |

512px vs 256px single model (seed-mean probs, s0-1): acc +.0011 (p=.23), F1 +.0011 (p=.24), AUC +.0001 (p=.39), McNemar p=.47. No gain.

| 20k stack, seeds 0-1 | acc | P | R | F1 | AUC | ens acc | ens F1 | Snopes AUC |
|---|---|---|---|---|---|---|---|---|
| + QVL 256px (baseline) | .908±.001 | .918 | .870 | .893 | .966 | .910 | .895 | .596 |
| + QVL 512px (swap) | .908±.001 | .918 | .870 | .894 | .966 | .910 | .896 | .603 |
| + QVL 256px + QVL 512px | .908±.001 | .918 | .870 | .893 | .966 | .910 | .895 | .604 |

Bootstrap vs baseline: swap acc +.0004 (p=.35), both +.0002 (p=.45); McNemar .79 / 1.0. Higher input resolution gives no measurable gain (negative result; 256px is enough).


### Reverse-image (Yandex) evidence for the LLM verifier (Dec 13; full table revimg/rev_table.csv)

Conditions: none = claim only; all_clean = Dec 6 wiki+web+caption evidence; revimg = Yandex reverse-image pages (source posts and leaks filtered); allrev = all_clean + revimg; revimg_raw = unfiltered (leak upper bound). p = one-sided bootstrap.

| dataset | model | cond | acc | P | R | F1 | AUC | AUC_CI | dAUC_vs_none | p_vs_none | dAUC_vs_allc | p_vs_allc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snopes | 14b | none | 0.709 | 0.714 | 0.986 | 0.828 | 0.755 | [0.707, 0.803] |  |  |  |  |
| snopes | 14b | all_clean | 0.798 | 0.834 | 0.892 | 0.862 | 0.808 | [0.762, 0.853] |  |  |  |  |
| snopes | 14b | revimg | 0.744 | 0.740 | 0.986 | 0.845 | 0.620 | [0.578, 0.663] | -0.135 | 1.000 | -0.188 | 1.000 |
| snopes | 14b | allrev | 0.810 | 0.846 | 0.896 | 0.870 | 0.829 | [0.785, 0.871] | 0.074 | 0.005 | 0.020 | 0.027 |
| snopes | 14b | revimg_raw | 0.732 | 0.736 | 0.969 | 0.837 | 0.668 | [0.621, 0.716] | -0.087 | 0.996 | -0.140 | 1.000 |
| snopes | 32b | none | 0.717 | 0.721 | 0.979 | 0.831 | 0.789 | [0.744, 0.830] |  |  |  |  |
| snopes | 32b | all_clean | 0.805 | 0.834 | 0.906 | 0.869 | 0.818 | [0.773, 0.863] |  |  |  |  |
| snopes | 32b | allrev | 0.810 | 0.841 | 0.903 | 0.871 | 0.838 | [0.793, 0.879] | 0.049 | 0.011 | 0.020 | 0.058 |
| snopes | vl7b4 | none | 0.704 | 0.739 | 0.903 | 0.812 | 0.671 | [0.614, 0.726] |  |  |  |  |
| snopes | vl7b4 | all_clean | 0.778 | 0.824 | 0.875 | 0.848 | 0.779 | [0.727, 0.828] |  |  |  |  |
| snopes | vl7b4 | revimg | 0.732 | 0.743 | 0.951 | 0.834 | 0.630 | [0.568, 0.690] | -0.041 | 0.970 | -0.149 | 1.000 |
| snopes | vl7b4 | allrev | 0.783 | 0.831 | 0.872 | 0.851 | 0.794 | [0.745, 0.842] | 0.124 | 0.000 | 0.015 | 0.060 |
| snopes | 14b+32b+vl7b4 ens | none | 0.714 | 0.717 | 0.986 | 0.830 | 0.784 | [0.738, 0.826] |  |  |  |  |
| snopes | 14b+32b+vl7b4 ens | all_clean | 0.803 | 0.835 | 0.899 | 0.866 | 0.820 | [0.769, 0.867] |  |  |  |  |
| snopes | 14b+vl7b4 ens | revimg | 0.741 | 0.738 | 0.986 | 0.844 | 0.640 | [0.579, 0.701] |  |  |  |  |
| snopes | 14b+32b+vl7b4 ens | allrev | 0.815 | 0.845 | 0.906 | 0.874 | 0.842 | [0.796, 0.886] |  |  |  |  |
| me | 14b | none | 0.647 | 0.650 | 0.990 | 0.785 | 0.538 | [0.474, 0.601] |  |  |  |  |
| me | 14b | all_clean | 0.610 | 0.677 | 0.764 | 0.718 | 0.596 | [0.532, 0.658] |  |  |  |  |
| me | 14b | revimg | 0.623 | 0.695 | 0.749 | 0.721 | 0.598 | [0.535, 0.661] | 0.060 | 0.028 | 0.001 | 0.488 |
| me | 14b | allrev | 0.593 | 0.678 | 0.713 | 0.695 | 0.583 | [0.520, 0.649] | 0.045 | 0.085 | -0.013 | 0.842 |
| me | 14b | revimg_raw | 0.637 | 0.701 | 0.769 | 0.733 | 0.608 | [0.545, 0.670] | 0.070 | 0.011 | 0.011 | 0.365 |
| me | 32b | none | 0.653 | 0.654 | 0.990 | 0.788 | 0.539 | [0.472, 0.606] |  |  |  |  |
| me | 32b | all_clean | 0.597 | 0.661 | 0.779 | 0.715 | 0.595 | [0.534, 0.658] |  |  |  |  |
| me | 32b | allrev | 0.570 | 0.651 | 0.728 | 0.688 | 0.573 | [0.510, 0.640] | 0.033 | 0.121 | -0.022 | 0.946 |
| me | vl7b4 | none | 0.590 | 0.680 | 0.697 | 0.689 | 0.540 | [0.473, 0.605] |  |  |  |  |
| me | vl7b4 | all_clean | 0.603 | 0.686 | 0.718 | 0.702 | 0.610 | [0.547, 0.674] |  |  |  |  |
| me | vl7b4 | revimg | 0.573 | 0.698 | 0.605 | 0.648 | 0.565 | [0.498, 0.629] | 0.025 | 0.150 | -0.045 | 0.937 |
| me | vl7b4 | allrev | 0.560 | 0.678 | 0.615 | 0.645 | 0.545 | [0.479, 0.611] | 0.005 | 0.427 | -0.065 | 1.000 |
| me | 14b+32b+vl7b4 ens | none | 0.647 | 0.651 | 0.985 | 0.784 | 0.540 | [0.476, 0.604] |  |  |  |  |
| me | 14b+32b+vl7b4 ens | all_clean | 0.607 | 0.671 | 0.774 | 0.719 | 0.630 | [0.569, 0.694] |  |  |  |  |
| me | 14b+vl7b4 ens | revimg | 0.630 | 0.706 | 0.738 | 0.722 | 0.592 | [0.525, 0.657] |  |  |  |  |
| me | 14b+32b+vl7b4 ens | allrev | 0.590 | 0.668 | 0.733 | 0.699 | 0.583 | [0.520, 0.653] |  |  |  |  |
| fd | 14b | none | 0.448 | 0.450 | 0.982 | 0.617 | 0.612 | [0.555, 0.667] |  |  |  |  |
| fd | 14b | all_clean | 0.605 | 0.545 | 0.782 | 0.643 | 0.662 | [0.611, 0.714] |  |  |  |  |
| fd | 14b | revimg | 0.560 | 0.508 | 0.976 | 0.668 | 0.644 | [0.604, 0.682] | 0.031 | 0.179 | -0.018 | 0.749 |
| fd | 14b | allrev | 0.619 | 0.557 | 0.776 | 0.649 | 0.678 | [0.627, 0.729] | 0.066 | 0.014 | 0.016 | 0.017 |
| fd | 14b | revimg_raw | 0.563 | 0.509 | 0.971 | 0.668 | 0.645 | [0.606, 0.684] | 0.033 | 0.165 | -0.016 | 0.729 |
| fd | vl7b4 | revimg | 0.584 | 0.524 | 0.888 | 0.659 | 0.678 | [0.624, 0.732] |  |  |  |  |
| fd | vl7b4 | allrev | 0.653 | 0.582 | 0.835 | 0.686 | 0.731 | [0.680, 0.780] |  |  |  |  |
| fd | 14b+32b ens | none | 0.453 | 0.453 | 0.994 | 0.622 | 0.598 | [0.542, 0.653] |  |  |  |  |
| fd | 14b+vl7b4 ens | revimg | 0.563 | 0.509 | 0.971 | 0.668 | 0.695 | [0.644, 0.745] |  |  |  |  |
| fd | 14b+vl7b4 ens | allrev | 0.635 | 0.567 | 0.818 | 0.670 | 0.701 | [0.649, 0.752] |  |  |  |  |
