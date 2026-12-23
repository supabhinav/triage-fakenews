## Cross-dataset improvement experiments (16 Dec 2026)
Code and raw output: scripts/cross_domain/ (xdom_llm.py, xdom_combo.py, xdom_smooth.py); raw output in results/tables/xdom_*. CPU only; inputs = per-post probabilities already computed (pattern experts from Kaggle account A, LLM/evidence scores in results/scores/llm).

**Protocol.** k ∈ {50, 100, 200} labelled target posts form a dev split; everything else is the test split. 50 repeated splits. Snopes splits are random. MediaEval splits are **event-grouped**: whole events go to dev until ≥ k posts, so test events are unseen (24 events; 42–50 valid splits). We report the mean over splits on the held-out posts, the Δ versus the best zero-shot system, and a Nadeau–Bengio corrected resampled t-test. Metrics: AUC, accuracy, macro-F1 and fake-class F1, all at the tuned threshold when one is learned.
Zero-shot references: Snopes, knowledge expert = mean logit of 14B / 32B / VL-7B with allrev evidence (AUC .835). MediaEval-EN, pattern expert = mean logit of fusion all+MLP, SigLIP LoRA, CLIP-L LoRA, CLIP-B/32 LoRA and Qwen-VL-3B LoRA (AUC .701).

### Methods (items 1, 2, 4)
- **gate_tuned** (item 1): p = σ(w·z_pat + (1−w)·z_know − b). w is picked by grid search for dev AUC and b by a dev macro-F1 threshold.
- **route_tuned** (item 1): a hard router. A post goes to the knowledge (evidence-LLM) expert when |p_pat − .5| < τ; τ is tuned on dev.
- **platt / thr** (item 4): per-domain Platt calibration, or a per-domain decision threshold.
- **stack_lr** (item 2): L2 logistic regression (C chosen by inner CV) over all expert logits: 10 pattern models plus 6 LLM/evidence scores.
- **emb_head** (item 2): a logistic head on frozen CLIP-B/32 + SigLIP-so400m image and text embeddings (PCA-128 each) plus the two expert logits.

### Results at k = 200 (mean over splits; Δ vs best zero-shot, p)
| target | method | AUC | acc | macro-F1 | fake-F1 | ΔAUC (p) | Δmacro-F1 (p) |
|---|---|---|---|---|---|---|---|
| Snopes | zero-shot knowledge+evidence | .837 | .816 | .762 | .875 | ref | ref |
| Snopes | gate_tuned | .830 | .798 | .761 | .854 | −.006 (.38) | +.004 (.86) |
| Snopes | route_tuned | .834 | .795 | .760 | .851 | −.002 (.89) | +.003 (.88) |
| Snopes | stack_lr (LLM scores only, 36) | .859 | .801 | .762 | .857 | +.029 (.11) | +.006 (.81) |
| Snopes | emb_head | .669 | .663 | .582 | .753 | −.168 (<.001) | −.175 (.005) |
| ME unseen events | zero-shot pattern | .716 | .649 | .640 | .676 | ref | ref |
| ME unseen events | gate_tuned | .638 | .593 | .568 | .657 | −.078 (.54) | −.072 (.38) |
| ME unseen events | route_tuned | .627 | .603 | .580 | .664 | −.090 (.48) | −.061 (.51) |
| ME unseen events | stack_lr | .476 | .511 | .465 | .605 | −.240 (.20) | −.175 (.21) |
| ME unseen events | emb_head | .550 | .564 | .461 | .589 | −.166 (.19) | −.180 (.20) |
| ME random splits (events shared) | emb_head | .978 | .831 | .812 | .860 | +.277 (<.001) | +.186 (.13) |
| ME random splits (events shared) | gate+emb_head | .957 | .842 | .822 | .876 | +.255 (<.001) | +.196 (.057) |

Platt calibration and a per-domain threshold change nothing on Snopes (Δ ≤ .01 for every metric and k). The zero-shot evidence ensemble is already calibrated at 0.5 for Snopes' 71% fake prior. On MediaEval with unseen events, calibrating the LLM scores *hurts* (macro-F1 −.17 at k=200, p = .02), because the LLM signal's direction differs between events. The k = 50 and 100 rows show the same pattern (see xdom_combo_out.txt).

### Label-free test-time aggregation (MediaEval)
Averaging each expert's logit over posts that share the same image needs no labels. Pattern AUC goes from .701 to .719 (Δ +.018; post bootstrap p = .21, event-cluster p = .29). Knowledge goes from .595 to .614 (n.s.), and accuracy and macro-F1 don't change. The direction is right but it isn't significant.

### Take-aways for the paper
1. Once evidence retrieval is in place, the knowledge branch is the ceiling on Snopes. Neither a target-tuned router nor few-shot stacking adds anything significant (best +.029 AUC, p = .11).
2. On MediaEval, target labels from *other events* do not help, and often hurt. Every few-shot method underperforms the zero-shot pattern expert on unseen events.
3. With random splits that share events, the same few-shot head jumps to AUC .96–.98. That comes from memorising events and images (91 images across 627 posts). Few-shot or "cross-domain" MediaEval numbers from random splits overstate transfer, so event-disjoint evaluation is essential. This matches the earlier event-disjoint QVL LoRA result (xdev: unseen-event AUC +.05 only).
4. Item 5 (caption+OCR-expanded LLM verification) has not been run yet (script: scripts/evidence/ev_capocr_llm.py).

## Follow-up experiments (17-20 Dec 2026)

### Calibration on a small target set (`xdom_calib.py`)
Same repeated-split protocol. On Snopes, temperature scaling fitted on 100 labelled claims lowers ECE of the knowledge+evidence
expert from .17 to .07 (p = .027); accuracy at 0.5 is unchanged. On MediaEval (unseen events) only the NLL gain is significant.
Tables: `results/tables/xdom_calib_table.csv`, `xdom_calib_out.txt`.

### Snopes text LoRA fused with the evidence ensemble (`snopes_text_lora_cv5.py`, `fuse_text_lora.py`)
Qwen2.5-7B text LoRA, 5-fold out-of-fold predictions, 5 seeds, equal-weight logit average with the zero-shot evidence ensemble.

| Snopes (412) | AUC | acc | macro-F1 | fake-F1 | dAUC vs zero-shot [95% CI] |
|---|---|---|---|---|---|
| zero-shot knowledge + evidence | .835 | .813 | .759 | .873 | ref |
| text LoRA (out of fold) | .842 | .777 | .704 | .851 | +.008 [-.049, +.066], n.s. |
| **fusion** | **.891** | .825 | .770 | .883 | +.056 [+.030, +.083], p < .001 |

This setting uses Snopes labels through cross-validation. It is target-supervised, **not** zero-shot transfer.

### TRIAGE with the Qwen2.5-VL-3B LoRA in the pattern expert (`triage.py` with `PAT=...,qvl3b_lora`, `triage_qvl_boot.py`)
Fakeddit AUC rises by .010 to .019 for every system (paired bootstrap, p < .001). Snopes and MediaEval AUC changes are small and
not significant. Tables: `results/tables/triage_qvl_summary.txt`, `triage_qvl_boot.txt`.

### Not finished: scripts included, no results yet
- Second LLM families (Phi-4, Llama-3.1-8B, Gemma-2-9B): `scripts/knowledge_experts/score_llm_family.py`
- Memorisation check (Snopes claims from 2020-22 vs 2025+), time-filtered evidence, wider evidence coverage:
  `scripts/evidence/ev_time_retrieve.py`, `ev_time_llm.py`, `ev_time_summary.py`
- Caption + OCR text as LLM input: `scripts/evidence/ev_capocr_llm.py`
