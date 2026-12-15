# Week 4, run 1: closing the Snopes gap (2026-12-02, Kaggle notebook)

Snopes = 412 posts (70.9% fake), zero-shot transfer, AUC is the main metric. Reference: Week 3 late fusion 0.595, Qwen-3B claim_true 0.696 (0.6957), week 2 few-shot best 0.605.

## Single prompts, zero-shot AUC
| Prompt | Qwen-3B | Qwen-7B (fp16, 2xT4, 0.69 s/post) |
|---|---|---|
| post_fake ("is this post fake?") | 0.647 | 0.569 |
| claim_true ("is this claim true?", image) | 0.696 | 0.670 |
| **claim_text (same, no image)** | 0.691 | **0.748** |
| factcheck ("would a fact-checker rate it true?") | 0.668 | 0.676 |
| img_support ("does the image genuinely support the text?") | 0.543 | 0.627 |
| claim_false ("is this claim false?", image) | 0.395 (inverted) | 0.529 |
| claim_false_text | 0.337 (inverted) | 0.436 (inverted) |

- New best zero-shot on Snopes: **Qwen-7B claim_text = 0.748** (+5.2 pt over the Week 3 best 0.696, +15.3 over late fusion 0.595).
- Negated "is it false?" prompts are inverted (AUC < 0.5): yes-bias / negation failure. Worth a sentence in the paper; these were included a priori in the "claim" ensembles, which is why the mean-logit ensembles (0.69-0.71) do not beat the best single prompt.
- Untrained rank-average of all+MLP with Qwen: 0.667-0.677 (image-text model drags Qwen down out of domain).

## Few-shot Snopes adaptation (k labelled Snopes posts, LR, 20 repeats, AUC on the rest)
| Features | k=20 | k=50 | k=100 |
|---|---|---|---|
| all+MLP only | 0.512 | 0.496 | 0.504 |
| Qwen-3B 3 prompts | 0.693 | 0.702 | 0.706 |
| Qwen-7B all 7 prompts | 0.681 | 0.695 | **0.725** |
| all+MLP + Qwen-3B + 7B (15) | 0.670 | 0.689 | 0.722 |

Takeaway: the CLIP/SigLIP fusion carries ~no signal on Snopes (0.50-0.54) even with labels; the knowledge signal (Qwen) is what transfers. Few-shot does not beat zero-shot 7B claim_text (0.748).

Next (run 2): score Qwen-7B claim_text + claim_true on all 8,210 Fakeddit posts, then fusion all + Qwen-3B + Qwen-7B on Fakeddit and Snopes (does it beat 0.866 / 0.937 on Fakeddit while lifting Snopes?).
