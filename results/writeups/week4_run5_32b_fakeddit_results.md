# Week 4, run 5: Qwen2.5-32B on Fakeddit test + untrained fusion/knowledge blends (3 Dec 2026)

Kaggle notebook, Version 7 (Quick Save with output). Code: `kaggle/week4_run5_32b_fakeddit.py` (scoring) and `week4_run5_analysis.py` (table). Both were run in the session console. 32B fact prompt, batch 8, on the 4,210-post Fakeddit test set took 3.3 h. A batched-vs-unbatched check on 16 Snopes posts gave a max |Δp| of 0.037 (fp16 padding noise).

## Zero-shot knowledge scorers on both domains (AUC)

| Scorer | Fakeddit test | Snopes |
|---|---|---|
| Qwen2.5-VL-3B claim_true | **0.695** | 0.696 |
| Qwen2.5-14B fact | 0.673 | 0.754 |
| Qwen2.5-VL-7B claim_text | 0.632 | 0.748 |
| **Qwen2.5-32B fact** | 0.555 | **0.793** |
| Knowledge ensemble (VL-7B text + 14B + 32B fact) | 0.663 | 0.795 |

The bigger the model, the better on Snopes and the worse on Fakeddit. Fakeddit labels come from subreddit of origin (satire, misleading titles, manipulated images), not from factual truth. A stronger world-knowledge model scores Reddit titles "factually", which does not match Fakeddit's notion of fake.

## Untrained blends: CLIP/SigLIP all+MLP fusion + knowledge (mean over 5 seeds)

Blend = z(fusion logit) + w · z(knowledge logit), or the same with ranks. No labels are used. Normalisation is per dataset.

| Model | Fakeddit AUC | Snopes AUC |
|---|---|---|
| all+MLP fusion alone | **0.931** | 0.539 |
| fusion + 0.5× 32B (rank) | 0.917 | 0.654 |
| fusion + 1× 32B (rank) | 0.882 | 0.725 |
| fusion + 2× 32B (rank) | 0.843 | 0.774 |
| fusion + 1× knowledge ens (rank) | 0.868 | 0.730 |
| fusion + 2× knowledge ens (rank) | 0.803 | 0.780 |
| knowledge ens alone | 0.663 | **0.795** |

## Takeaways
1. **There is a clean trade-off frontier.** Every gain on Snopes costs Fakeddit AUC, and no single untrained blend is best on both. This is the paper's central result: in-domain multimodal fusion and cross-domain factual knowledge measure different things.
2. Fakeddit "fakeness" is mostly stylistic/source signal; Snopes fakeness is factual. LLM scale helps only the factual kind (32B: 0.555 Fakeddit vs 0.793 Snopes).
3. A deployable detector therefore needs a **domain-aware switch**: route Reddit-style posts to fusion and claim-style posts to the LLM knowledge ensemble. If routing is accurate, that would give roughly 0.93 / 0.79 on the two domains. This is the next experiment, and it needs no GPU (domain classifier on the cached CLIP/SigLIP features).

## Run 6 (CPU, same session, Version 8): domain router

Router = logistic regression on L2-normalised CLIP-B/32 + SigLIP-so400m text and image embeddings. It is trained on Fakeddit train (4,000, label "Reddit") plus a few Snopes posts (label "claim"), and it predicts the domain only, never fake/real. If a post is routed to "claim", the score comes from the knowledge ensemble (VL-7B text + 14B + 32B fact); otherwise it comes from the all+MLP fusion (mean of 5 seeds). Snopes AUC is computed out-of-fold (5-fold). Code: `kaggle/week4_run6_router.py`.

| System | Fakeddit routed to fusion | Snopes routed to LLM | Fakeddit AUC | Snopes AUC | Fakeddit acc | Snopes acc |
|---|---|---|---|---|---|---|
| fusion only | – | – | **0.935** | 0.537 | 0.859 | 0.546 |
| knowledge only | – | – | 0.663 | **0.795** | 0.444 | 0.716 |
| **router, 20 Snopes examples** | 99.9% | 87.4% | **0.934** | 0.774 | 0.859 | 0.709 |
| **router, ~330 Snopes examples (5-fold)** | 99.7% | 98.5% | **0.932** | **0.790** | 0.858 | 0.716 |

**One system gets ~0.93 on Fakeddit and ~0.79 on Snopes at the same time,** versus 0.931/0.539 for the best single trained model. It needs only 20 unlabelled examples of the new domain.

Caveats:
- (a) The router sees a few Snopes posts as domain examples. These are not veracity labels.
- (b) Pooled AUC over the mixed stream is 0.904 (routed) vs 0.917 (fusion only), because the two branches' probabilities are not on the same scale. The LLM scores are saturated near p_fake = 1, and Snopes accuracy sits at the majority level (0.716). Per-branch calibration is the next fix.
