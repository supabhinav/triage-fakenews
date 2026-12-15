# Third cross-domain test: MediaEval 2016 (Twitter), zero-shot from Fakeddit

Run: 2026-12-04 on Kaggle (account A, 2x T4). Scripts: `kaggle/mediaeval/`. Raw outputs: Kaggle `/kaggle/working/results` (me_table.csv, me_boot.csv, me_fewshot.csv, me_per_event.csv, me_router.json, *_me_lora_s*.json).

**Data.** MediaEval 2016 "Verifying Multimedia Use" test set (Boididou et al. 2018, IJMIR 7(1):71-86). Cleaning: 2,228 posts, minus 1,111 video posts, URLs stripped, English kept via lingua, then deduplicated. That leaves **627 English posts, 65.1% fake, 91 images, 24 events**. The ids md5 is fbd01149... All models are trained on Fakeddit only, with no MediaEval data, except in the few-shot section.

**Metrics.** Fake is the positive class. 95% CIs come from a post-level bootstrap. "AUC CI (event)" is a cluster bootstrap over the 24 events, which is the honest CI here because posts within an event share an image. Thresholds are fixed at 0.5 or set by Fakeddit validation, never tuned on MediaEval.

## Table M1: zero-shot results

| Model | Acc | P (fake) | R (fake) | F1 (fake) | Macro-F1 | AUC [95% CI] | AUC CI (event) | Fakeddit acc / AUC |
|---|---|---|---|---|---|---|---|---|
| Majority (always fake) | .651 | .651 | 1.00 | .788 | .394 | .500 | | |
| CLIP B/32 frozen concat + linear (paper baseline), 5 seeds | .553 | .817 | .404 | .541 | .553 | .651 [.606, .695] | [.392, .819] | .821 / .898 |
| CLIP B/32 frozen concat + MLP, 5 seeds | .483 | .818 | .265 | .400 | .473 | .663 [.618, .708] | [.393, .826] | .832 / .908 |
| **CLIP B/32 LoRA r16 (paper method)**, 5 seeds | .598 | .781 | .532 | .633 | .595 | .688 [.643, .732] | [.495, .842] | .842 / .911 |
| all+MLP frozen fusion (CLIP+SigLIP), 5 seeds | .498 | .744 | .348 | .474 | .497 | .656 [.606, .703] | [.396, .781] | .858 / .931 |
| SigLIP-so400m LoRA r16, 1 seed (3 ep) | .659 | .696 | .846 | .763 | .576 | .623 [.576, .669] | [.453, .767] | .858 / .928 |
| CLIP-L/14-336 LoRA r16, 2 seeds | **.672** | .743 | .757 | .750 | **.636** | .675 [.633, .718] | [.467, .837] | .863 / .932 |
| Late: all+MLP + Qwen-3B (week 3), 5 seeds | .480 | .750 | .302 | .430 | .476 | .666 [.617, .710] | [.430, .791] | .866 / .938 |
| **Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B**, seed 0 | .536 | .775 | .404 | .531 | .536 | **.705 [.659, .748]** | [.485, .832] | **.881 / .951** |
| Late, same without Qwen | .577 | .783 | .485 | .599 | .576 | .701 [.656, .745] | [.447, .835] | .874 / .943 |
| Qwen2.5-VL-3B post_fake (image) | .496 | .877 | .262 | .404 | .484 | .566 | [.416, .793] | |
| Qwen2.5-VL-3B claim_true (image) | .574 | .681 | .650 | .665 | .540 | .586 | [.419, .785] | |
| Qwen2.5-VL-3B claim_text | .605 | .660 | .809 | .727 | .505 | .620 | [.464, .811] | |
| Qwen2.5-VL-7B post_fake (image) | .413 | .813 | .128 | .220 | .375 | .556 | [.410, .805] | |
| Qwen2.5-VL-7B claim_true (image) | .553 | .633 | .745 | .685 | .460 | .531 | [.365, .750] | |
| Qwen2.5-VL-7B claim_text | .558 | .620 | .831 | .710 | .392 | .495 | [.350, .742] | |
| Qwen2.5-14B fact | .649 | .652 | .988 | .786 | .410 | .551 | [.381, .784] | |
| Qwen2.5-14B claim | .605 | .637 | .914 | .751 | .398 | .510 | [.359, .759] | |
| Qwen2.5-32B fact (4-bit) | .657 | .656 | .995 | .791 | .422 | .560 [.516, .606] | [.411, .787] | |
| Knowledge ens (VL-7B text + 14B + 32B fact; Snopes recipe) | .654 | .654 | .995 | .789 | .412 | .548 [.503, .593] | [.381, .799] | |
| Router -> all+MLP or knowledge ens | .498 | .731 | .360 | .483 | .497 | .649 | [.383, .776] | |
| Router -> late BEST or knowledge ens | .534 | .761 | .414 | .537 | .534 | .690 [.644, .734] | [.465, .818] | |

The domain router sends only 2.7% of MediaEval posts to the LLM branch (most of brussels_explosions 29%, woman_14_children 33%, immigrants 24%). So it correctly treats MediaEval as "social-media-like" rather than Snopes-like.

## Table M2: paired bootstrap (AUC difference)

| A vs B | ΔAUC, post-level [95% CI], p | ΔAUC, event-cluster [95% CI], p |
|---|---|---|
| Knowledge ens − Late BEST | −.157 [−.209, −.104] | −.119 [−.329, +.162] |
| Late BEST − CLIP B/32 LoRA (paper) | +.017 [−.025, +.062], p=.24 | +.005 [−.191, +.179], p=.46 |
| Qwen-32B − Qwen-14B (fact) | +.009 [−.020, +.037], p=.26 | +.009 [−.057, +.068] |
| Router(late BEST) − Late BEST | −.015 [−.035, +.001] | −.018 [−.055, +.006] |

## Table M3: few-shot on MediaEval (logistic regression on frozen scores; 20 reps)

AUC by feature set. "random" samples the k training posts from all events. "event-disjoint" trains on some events and tests on unseen events.

| k | Split | Fusion only (late BEST logit) | Knowledge only (3 LLM scores) | Fusion + knowledge | Fusion + all LLM scores |
|---|---|---|---|---|---|
| 20 | random | .683 | .511 | .642 | .660 |
| 20 | event-disjoint | .569 | .480 | .517 | .523 |
| 50 | random | .706 | .532 | .690 | .714 |
| 50 | event-disjoint | .556 | .496 | .506 | .520 |
| 100 | random | .706 | .553 | .710 | **.744** |
| 100 | event-disjoint | .635 | .493 | .533 | .544 |

## Findings (for the paper)

1. **The Snopes pattern reverses.**
   - On Snopes, LLM world knowledge won: Qwen-32B reached .793 AUC and image–text models were near chance.
   - On MediaEval it is the other way round. The Fakeddit-trained image–text models transfer partly, with AUC .65 to .71. All LLM prompts are near chance (.50 to .62), and the knowledge ensemble is .548.
   - The post-level gap (+.157 AUC for late BEST over the knowledge ensemble) is large and significant. With only 24 events, though, the event-cluster CI crosses zero, so it should be reported as a strong trend.
   - The likely reason: MediaEval fakes are mostly real photos reused out of context, attached to plausible tweet text, so there is no false factual claim for an LLM to check.
2. **Scaling the LLM does not help here** (14B .551 → 32B .560, n.s.). Snopes scaled from .714 to .793.
3. **Accuracy at a fixed threshold is near or below majority.**
   - Fakeddit-calibrated thresholds under-predict "fake" on MediaEval: recall is .27 to .53 for most image–text models.
   - The LLMs get F1 ≈ .79 only by calling almost everything fake (recall ≥ .99, macro-F1 ≈ .41).
   - The paper should therefore lead with AUC and macro-F1 and report the majority baseline. This is the same critique we made of the base paper's Snopes accuracy (.714 ≈ majority .709).
4. **Our best system is also the best here**, but not by a significant margin. The late fusion that sets Fakeddit SOTA (.881 acc / .951 AUC) has the highest MediaEval AUC (.705), versus .688 for the paper's CLIP+LoRA method (+.017, n.s.).
5. **The router is safe.** It keeps the in-domain branch for social-media-like posts, costing only −.015 AUC (n.s.) against late BEST alone. A single system therefore covers Fakeddit (.93+), Snopes (.79) and MediaEval (.69) without being told the domain.
6. **Few labels help only within known events.**
   - With 100 labelled MediaEval posts from random events, fusion + LLM scores reaches .744 AUC.
   - When test events are unseen (event-disjoint), it drops to .52 to .63, so most of the few-shot gain is event memorisation. This is a useful honesty point for the paper.
7. **Per-event behaviour is extreme.**
   - Late BEST gets 0% on pakistan_explosion (43 fake posts) and rio_moon (30) but 87% on attacks_paris (106 posts, mostly real).
   - Results are dominated by a few large events (fuji_lenticular 139, attacks_paris 106), which is why event-level CIs matter.

## Caveats

- **Fewer seeds than planned.** Quota and an idle-timeout restart meant SigLIP LoRA has 1 seed trained for 3 epochs instead of 6, and CLIP-L LoRA has 2 seeds. Late fusion with those models uses seed 0 only, so those rows have no seed variance.
- **Blank-image runs were discarded.** After the session restart, two LoRA runs (SigLIP s0, CLIP-L s1) trained on blank images because the image cache in /tmp was not persisted. They were discarded (kept in results/bad_noimg) and retrained with images. The rows above use only the retrained models.
- **Re-trained models still match earlier runs.** Their Fakeddit numbers (SigLIP .858, CLIP-L s1 .863, late BEST .881 / .951) match the earlier runs, which is a sanity check.
- **Qwen-32B covers only the English subset.** It was run on the 627 English posts; the other LLMs were also scored on all 868 multilingual posts.
