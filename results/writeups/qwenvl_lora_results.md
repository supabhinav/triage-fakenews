# Qwen2.5-VL-3B LoRA fine-tune on Fakeddit (Dec 7 2026)

Run on Kaggle (account A, 2x T4), 14:12-18:26 UTC (~4.3 GPU h). Scripts: `kaggle/qvl/` (qvl_lora.py, qvl_analysis.py, go_qvl.sh, go_qvl2.sh).
Raw tables: Kaggle `/kaggle/working/results/qvl_tables.md`.

## Method
- Base: Qwen/Qwen2.5-VL-3B-Instruct, fp16, vision tower frozen. LoRA r=16, alpha=32, dropout .05 on every LLM linear (q,k,v,o,gate,up,down): 29.9M trainable params.
- Task: the image plus the prompt "Post text: "<title>" ... Is this post fake or misleading (satire, manipulated/photoshopped image, false image-text connection, false claim)? Answer Yes or No."
  The training loss is a 2-way cross-entropy over the Yes/No logits at the answer position, and p_fake = softmax(Yes, No)[Yes]. This uses the same scoring as the zero-shot Qwen runs, so the before/after comparison is clean.
- Training: per-seed split (train 3600 / val 400), batch 4 x grad-accum 4, AdamW lr 1e-4 with cosine decay and 5% warm-up, 2 epochs, images up to 256x28x28 px, checkpoint chosen by best val AUC. About 37 min per epoch on one T4.
- Test: the authors' 4210-post validation set (fixed). Snopes (412) and MediaEval-EN are zero-shot cross-domain sets.
- Stacks: per-seed logistic regression on the 400 val logits, the same protocol as all earlier late-fusion results. FULL = fusion all+MLP + CLIP-L-LoRA + DeBERTa + Qwen-3B zero-shot. SigLIP-LoRA is left out because only seed 0 survives in the Kaggle working dir. To compare on 4 seeds, CLIP-L-LoRA and DeBERTa seeds 2-3 were retrained in this run.

## Table 1. Single model (Fakeddit test, fake-class P/R/F1)
| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B zero-shot | .565 | .504 | .879 | .641 | .695 | .696 | - |
| Qwen2.5-VL-3B LoRA s0 | .881 | .889 | .834 | .861 | .949 | .638 | .635 |
| Qwen2.5-VL-3B LoRA s1 | .878 | .889 | .826 | .857 | .948 | .624 | .632 |
| Qwen2.5-VL-3B LoRA s2 | .877 | .881 | .836 | .858 | .946 | .635 | .652 |
| Qwen2.5-VL-3B LoRA s3 | .876 | .865 | .852 | .858 | .943 | .644 | .652 |
| **QVL-LoRA mean (4 seeds)** | **.878** | .881 | .837 | .859 | .947 | .635 | .643 |
| ref: CLIP-L-LoRA (wk5) | .861 | | | | | | |
| ref: paper CLIP+LoRA r16 | .833 | .881 | | .794 | | | |

Fine-tuning lifts Qwen-VL from 56.5% to 87.8% accuracy. It is now the strongest single model in the project (CLIP-L LoRA .861, DeBERTa .820), and it alone beats the paper on accuracy and F1. Seed spread is small (.876-.881).

## Table 2. Late-fusion stacks (4 seeds 0-3; mean±sd; ens = average over seeds)
| stack | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | Snopes AUC |
|---|---|---|---|---|---|---|---|---|---|
| FULL (previous best 4k stack) | .887±.002 | .888±.006 | .852±.009 | .869±.003 | .953 | .887 | .886 | .870 | .634 |
| **FULL + Qwen-VL-LoRA** | **.898±.002** | **.900±.008** | **.865±.005** | **.882±.002** | **.960** | **.901** | **.907** | **.886** | .638 |
| FULL, Qwen zero-shot -> Qwen-VL-LoRA | .896±.001 | .902±.009 | .858±.008 | .879±.001 | .959 | .898 | .902 | .882 | .613 |
| fusion + CLIP-L-LoRA + Qwen-VL-LoRA | .896±.002 | .901±.011 | .859±.009 | .879±.001 | .959 | .897 | .902 | .881 | .613 |
| fusion + Qwen zero-shot | .868±.003 | .867±.012 | .827±.011 | .847±.003 | .939 | .873 | .875 | .852 | .591 |
| fusion + Qwen-VL-LoRA | .891±.001 | .897±.010 | .851±.011 | .873±.002 | .956 | .892 | .899 | .875 | .598 |

LR weights in FULL+QVL: fusion .25, CLIP-L .24, DeBERTa .02, Qwen zero-shot .20, QVL-LoRA .27. The stack uses QVL-LoRA the most, and DeBERTa drops out.

## Significance (paired bootstrap on seed ensembles, 2000 resamples, one-sided p that the gain is <= 0)
- FULL + QVL-LoRA vs FULL: acc +.0140 (p<.001), P +.0207 (p<.001), R +.0109 (p=.025), F1 +.0156 (p<.001), AUC +.0062 (p<.001). McNemar p=2.8e-6.
- FULL with zero-shot Qwen replaced by QVL-LoRA: acc +.0107 (p<.001), F1 +.0118 (p=.001), AUC +.0057 (p<.001). McNemar p=.0013.
- fusion + CLIP-L + QVL-LoRA, a 3-model stack with no DeBERTa or zero-shot LLM: acc +.0097 (p=.002) vs FULL. It is cheaper and still better.
- fusion + QVL-LoRA vs fusion + Qwen zero-shot: acc +.020, F1 +.023, AUC +.016 (all p<.001). McNemar p=1.4e-7.

## Takeaways for the paper
1. This is the new best 4k-train result: 89.8% acc (seed mean), 90.1% for the seed ensemble, fake-F1 .882/.886, precision .900/.907, AUC .960. It beats every paper metric by a wide margin (acc +6.5 pts, F1 +8.8 pts vs paper Table 7 .794, precision .907 vs .881).
2. Even trained on 4k posts, it comes close to the 20k-trained stack (.898 acc / .960 AUC from Dec 5). More data and a fine-tuned VLM appear complementary, so a 20k QVL-LoRA run is the natural next step.
3. A fine-tuned 3B VLM alone (.878) beats all CLIP/SigLIP LoRA models and the earlier 4-model late-fusion stack of week 3 (.866).
4. Cross-domain: fine-tuning does **not** transfer. QVL-LoRA scores Snopes AUC .635 (zero-shot .696) and Snopes acc ~.46 at thr .5, while MediaEval rises slightly to .643. This supports the TRIAGE framing: in-domain specialists versus the zero-shot/evidence LLM branch for out-of-domain posts.

## Caveats
- One Snopes post gave NaN (fp16 overflow) for every seed, and it was set to 0.5. This affects only Snopes numbers, by at most 1/412.
- The comparison uses 4 seeds (0-3), not 5. Seed 4 was skipped to save quota.
- SigLIP-LoRA is missing from FULL because only seed 0 survives on Kaggle. The week-5 5-seed FULL with SigLIP was .884 acc, very close to the .887 here.
- Kaggle GPU quota this week: about 23.5/30 h used after this run.

---
# Part 2: Qwen-VL-LoRA on the 20k training set (Dec 7-8, 18:35-22:58 UTC, ~4.4 GPU h)

Setup: same recipe as Part 1, trained on `train_20000_{seed}` (Dec 5 scaling split: the 3600 original train posts plus 16.4k extra Fakeddit posts; val and test unchanged). Each seed trained for 1 epoch, with a 215-min time cap that ended it at step 4911 (s0) and 4716 (s1) of 5000, and a val check at the half-epoch. Seeds 0 and 1 ran in parallel. Seed 0 was restarted with a guard that skips fp16-overflow (non-finite loss) batches; 6 of about 4900 batches were skipped. Tag `sc20000_qvl3b_lora`. Raw table: Kaggle `results/qvl_tables_20000.md`.

## Single model (Fakeddit test)
| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| QVL-LoRA 20k s0 | .886 | .895 | .840 | .867 | .956 | .596 | .565 |
| QVL-LoRA 20k s1 | .890 | .903 | .840 | .871 | .955 | .592 | .556 |
| QVL-LoRA 4k (4-seed mean, Part 1) | .878 | .881 | .837 | .859 | .947 | .635 | .643 |
| ref: CLIP-L LoRA 20k (Dec 5) | .879 | | | | | | |

Val acc reached .900 for both seeds at the end of training (.86 at the half-epoch). Going from 4k to 20k adds about +1 pt acc and +.008 AUC to the single model. Cross-domain AUC drops further (Snopes .59, ME .56), so in-domain specialisation grows with more Fakeddit data.

## 20k late-fusion stacks (seeds 0-1; per-seed LR on val logits)
| stack | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC |
|---|---|---|---|---|---|---|---|---|---|
| 20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot), Dec 5 best | .898±.002 | .908 | .856 | .881 | .960 | .903 | .913 | .887 | .962 |
| **20k stack + QVL-LoRA(20k)** | **.908±.001** | **.918** | **.870** | **.893** | **.966** | **.910** | **.923** | **.895** | **.967** |
| 20k stack + QVL-LoRA(4k) | .904 | .916 | .862 | .888 | .964 | .908 | .920 | .893 | .966 |
| 20k stack, Qwen zero-shot -> QVL-LoRA(20k) | .906 | .916 | .868 | .891 | .966 | .911 | .924 | .896 | .967 |
| fusion20k + CLIP-L20k + QVL-LoRA(20k) (3 models) | .908 | .919 | .868 | .893 | .966 | .909 | .920 | .894 | .967 |

LR weights for 20k stack + QVL: fusion .15, CLIP-L .21, DeBERTa -.06, Qwen zero-shot .22, QVL-LoRA .42. QVL-LoRA dominates.

Paired bootstrap vs the 20k stack (seed ensembles, one-sided):
- + QVL-LoRA(20k): acc +.0069 (p=.004), P +.0099 (p=.004), R +.0059 (p=.10), F1 +.0078 (p=.006), AUC +.0050 (p<.001). McNemar p=.010.
- + QVL-LoRA(4k): acc +.0052 (p=.011), F1 +.0060 (p=.012), AUC +.0040 (p<.001).
- zero-shot Qwen replaced by QVL-LoRA(20k): acc +.0077 (p=.003), F1 +.0089 (p=.003).
- 3-model stack fusion + CLIP-L + QVL-LoRA(20k): acc +.0054 (p=.043), AUC +.0050 (p<.001). It is the simplest stack and matches the best one.

## Headline (new overall best)
**90.8% acc (seed mean), 91.0% for the seed ensemble; fake P .918/.923, R .870, F1 .893/.895, AUC .966/.967** on the authors' 4210-post test set.
Compared with the paper (CLIP+LoRA r16, 83.3% acc, F1 .794, P .881): acc +7.5 pts, F1 +9.9 pts, P +3.7 pts.
Note that only 2 seeds are available at 20k, because the CLIP-L/DeBERTa 20k components exist only for seeds 0-1.
Kaggle GPU quota after this run: about 28/30 h used this week (resets Sat 00:00 UTC).
