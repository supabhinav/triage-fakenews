# Week 4, run 3: text-only LLM knowledge scorers (2–3 Dec 2026)

Kaggle notebook, Version 4 (Quick Save with output). Every score comes from the next-token p(Yes)/p(No) with no training. Fakeddit test = 4,210 posts, Snopes = 412 posts (70.9% fake).

The prompts:
- **claim**: "Claim: ... is this claim true?"
- **fact**: "You are a professional fact-checker ... would you rate it True or Mostly True?"

## Single scorers, zero-shot AUC

| Scorer | Input | Fakeddit test | Snopes |
|---|---|---|---|
| Qwen2.5-VL-3B claim_true (wk3) | image + text | **0.695** | 0.696 |
| Qwen2.5-VL-7B claim_text (run 1) | text | 0.632 | 0.748 |
| Qwen2.5-7B-Instruct claim | text | 0.622 | 0.732 |
| Qwen2.5-7B-Instruct fact | text | 0.645 | 0.713 |
| Qwen2.5-14B-Instruct (4-bit) claim | text | 0.620 | 0.739 |
| **Qwen2.5-14B-Instruct (4-bit) fact** | text | 0.673 | **0.757** (new best single) |

## Knowledge ensembles, zero-shot (mean logit, no training)

| Ensemble | Fakeddit AUC | Snopes AUC |
|---|---|---|
| all 4 text-LLM scores | 0.655 | 0.759 |
| 7B-VL text + 7B/14B claim | 0.635 | 0.761 |
| 7B-VL text + all 4 LLM | 0.655 | 0.763 |
| **all 7 knowledge scores** | 0.670 | **0.766** |

Bootstrap, Snopes AUC (2,000 resamples), all-knowledge ensemble vs 7B-VL claim_text: **+0.019**, 95% CI [-0.012, 0.050], p = 0.115. The ensemble is the best number so far, but the gain over 0.748 is not yet significant with only 412 posts.

## Late fusion with all+MLP (trained on Fakeddit val, 5 seeds)

| Model | Fakeddit acc | Fakeddit AUC | Snopes AUC |
|---|---|---|---|
| all+MLP + Qwen-3B (week-3 best) | **0.866** | **0.938** | 0.594 |
| all+MLP + 7B/14B claim | 0.855 | 0.931 | 0.571 |
| all+MLP + Qwen-3B + all 4 LLM | 0.863 | 0.936 | 0.602 |

## Takeaways
1. Text-only LLM knowledge transfers to Snopes (0.71–0.76 AUC) but is weak on Fakeddit (0.62–0.67). It is the mirror image of CLIP/SigLIP fusion, which gets 0.94 on Fakeddit and 0.54 on Snopes.
2. A bigger model plus a fact-checker persona helps a little: 14B fact 0.757 > 7B 0.713–0.732. Averaging all knowledge scorers reaches 0.766.
3. Fakeddit-trained fusion again gives the knowledge scores near-zero weight, so Snopes stays at about 0.60. Robust detection needs the knowledge branch kept separate (zero-shot or domain-gated), not learned from in-domain labels.
4. The LLMs answer "not true" for about 93% of posts (strong prior). Scores are still well ranked (AUC), but accuracy at a 0.5 threshold sits near the majority baseline. Calibration is the next fix.

## Implementation note
Scores were saturated, which caused a bug: about 93% of p_fake > 1 - 1e-4, so the shared `logit()` helper (clip 1e-4) collapsed the LLM scores to ties. W7 was re-run with clip 1e-15. The tables above use the corrected values, and the singles use the unclipped AUCs printed in W6. The source notebook `kaggle/week4_run3_textllm.ipynb` still has the 1e-4 clip in K5. Change it to 1e-15 before re-running.
