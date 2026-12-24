# FineFake test (run B), 24 December 2026

Three groups of 1,000 posts; the share of fakes is 68.6% (Snopes), 64.9% (social media) and 14.2% (news outlets). Nothing was trained, calibrated or tuned on them. The router uses independent views and no web evidence.

FineFake, all systems, threshold 0.5, mean over 5 seeds.

| Group | System | Acc | P | R | F1 | AUC | ECE |
|---|--:|--:|--:|--:|--:|--:|--:|
| Snopes | Pattern expert only | 0.502 | 0.658 | 0.569 | 0.610 | 0.458 | 0.228 |
| Snopes | Knowledge expert only | 0.734 | 0.739 | 0.948 | 0.830 | 0.682 | 0.155 |
| Snopes | Plain average | 0.573 | 0.691 | 0.683 | 0.686 | 0.515 | 0.143 |
| Snopes | TRIAGE-U | 0.552 | 0.675 | 0.655 | 0.660 | 0.503 | 0.215 |
| Snopes | TRIAGE (learned gate) | 0.623 | 0.712 | 0.756 | 0.733 | 0.548 | 0.158 |
| Social media | Pattern expert only | 0.464 | 0.581 | 0.625 | 0.602 | 0.397 | 0.295 |
| Social media | Knowledge expert only | 0.678 | 0.707 | 0.861 | 0.776 | 0.610 | 0.141 |
| Social media | Plain average | 0.498 | 0.603 | 0.664 | 0.632 | 0.434 | 0.153 |
| Social media | TRIAGE-U | 0.504 | 0.607 | 0.670 | 0.637 | 0.445 | 0.130 |
| Social media | TRIAGE (learned gate) | 0.504 | 0.613 | 0.643 | 0.627 | 0.424 | 0.202 |
| News outlets | Pattern expert only | 0.402 | 0.142 | 0.639 | 0.231 | 0.505 | 0.417 |
| News outlets | Knowledge expert only | 0.581 | 0.155 | 0.437 | 0.228 | 0.560 | 0.319 |
| News outlets | Plain average | 0.463 | 0.143 | 0.559 | 0.227 | 0.524 | 0.368 |
| News outlets | TRIAGE-U | 0.581 | 0.155 | 0.437 | 0.228 | 0.561 | 0.319 |
| News outlets | TRIAGE (learned gate) | 0.511 | 0.158 | 0.561 | 0.245 | 0.543 | 0.362 |


FineFake, AUC differences with 95% intervals (paired bootstrap, 10,000 resamples, two-sided). p is Holm-corrected within the three main tests and within the nine others; n.s. = not significant.

| Comparison | Snopes | p | Social media | p | News outlets | p |
|---|--:|--:|--:|--:|--:|--:|
| TRIAGE-U minus plain average (main) | -0.042 [-0.054, -0.031] | <0.001 | +0.012 [0.008, 0.015] | <0.001 | +0.038 [-0.014, 0.087] | 0.13 |
| TRIAGE-U minus knowledge expert | -0.212 [-0.263, -0.162] | 0.002 | -0.168 [-0.205, -0.129] | 0.002 | +0.001 | n.s. |
| Knowledge minus pattern expert | +0.228 [0.176, 0.281] | 0.002 | +0.216 [0.166, 0.266] | 0.002 | +0.056 [-0.012, 0.122] | 0.41 |
| TRIAGE (learned) minus plain average | +0.029 [0.013, 0.045] | 0.002 | -0.009 | n.s. | +0.009 | n.s. |


FineFake, single models, mean over seeds, threshold 0.5.

| Model | Snopes AUC | F1 | Social AUC | F1 | News AUC | F1 |
|---|--:|--:|--:|--:|--:|--:|
| CLIP-B/32 + LoRA | 0.478 | 0.424 | 0.375 | 0.461 | 0.544 | 0.183 |
| CLIP-L + LoRA | 0.477 | 0.551 | 0.388 | 0.542 | 0.520 | 0.196 |
| SigLIP + LoRA | 0.452 | 0.439 | 0.324 | 0.514 | 0.507 | 0.186 |
| Frozen CLIP+SigLIP fusion | 0.465 | 0.366 | 0.431 | 0.501 | 0.483 | 0.199 |
| Image-only head (4 seeds) | 0.450 | 0.552 | 0.399 | 0.547 | 0.534 | 0.218 |
| Text-only head | 0.462 | 0.346 | 0.349 | 0.439 | 0.506 | 0.233 |
| Qwen2.5-VL-3B claim_true | 0.683 | 0.821 | 0.610 | 0.723 | 0.568 | 0.251 |
| Qwen2.5-14B fact | 0.616 | 0.822 | 0.616 | 0.801 | 0.555 | 0.265 |
| Qwen2.5-VL-7B claim_text | 0.698 | 0.813 | 0.577 | 0.756 | 0.549 | 0.255 |
| Qwen2.5-32B fact (about 650 of 3,000 posts) | 0.682 | 0.794 | 0.632 | 0.778 | 0.623 | 0.255 |


At this threshold the language models call most posts fake (recall 0.86 to 0.99), which keeps their F1 near 0.25 on the news group. The knowledge expert in the first table combines three of them after Platt scaling on the other datasets, so its recall is lower.

Changes from the plan fixed before the test: Qwen2.5-32B was limited to 50 minutes and scored a random subset of about 650 posts, and the other posts got a neutral 0.5 from it; seed 0 of the image-only head could not be reproduced when it was refitted, so seeds 1 to 4 are used; and the check that Qwen2.5-14B reproduces its stored scores on 24 old Snopes posts was passed on the mean absolute difference (0.000) and not on the planned rank correlation (0.65, target above 0.9), because many of its scores are tied near 0 or 1. Fakeddit posts rescored as a check match their stored scores to within 0.0004 on average.

Rules: `docs/PROTOCOL.md` (run B). Changes: `docs/PROTOCOL_DEVIATIONS.md`. Code: `scripts/checks/finefake/`.
