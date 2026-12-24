# Test protocol, frozen 23 Dec 2026 before any of these results existed

Applies to three new runs. Anything changed after the first result is seen must be listed under "Deviations".

General rules
- Fake = 1. Threshold 0.5. Metrics: accuracy, fake-class precision / recall / F1, AUC (primary metric named per run).
- No model, prompt, weight, threshold, calibration or seed is chosen with any label from the new test posts.
- Each test set is scored once. All systems listed are reported, whatever the outcome.
- Intervals and p values: 10,000 paired bootstrap resamples, two-sided. Holm correction inside each run's listed comparisons.
- Posts are excluded only by the rules below, all applied before scoring. A model that returns no score gets 0.5 and is counted.

## Run A. Unused Fakeddit posts
Question: is the gain over the base-paper method real, or partly tuned to the 4,210 posts we tested on many times?
- Source: official Fakeddit multimodal TEST split. Target 3,000 posts, fake share 44.2% (same as our 4,210), random seed 20261223.
- Excluded: ids, normalised titles and image URLs found in our 4,000 train, 4,210 test or 16,400 extra training posts; repeated titles or URLs; dead images; images whose 64-bit difference hash is within 4 bits of a training image or of an already selected post.
- Systems trained on the 4k split: (1) CLIP B/32 + LoRA r16, the base-paper method; (2) frozen CLIP+SigLIP fusion; (3) 4k stack = logistic regression on validation logits of fusion, SigLIP LoRA, CLIP-L LoRA, Qwen-3B zero-shot; (4) stack + QVL-LoRA. Trained on 20k: (5) CLIP B/32 + LoRA; (6) 20k stack + QVL = fusion, CLIP-L LoRA, Qwen-3B, QVL-LoRA. The published 20k stack also has DeBERTa, whose checkpoint was not kept; its weight was near zero. (6) without it is compared with its own old-test score, not with the published .906. Stackers are fitted on the 400 validation posts only.
- Seeds 0, 1, 2, whichever have saved checkpoints. No retraining of LoRA models. A comparison uses only seeds both systems have.
- Primary: accuracy of (3) minus (1), seed ensembles. Secondary: AUC of (3) minus (1); accuracy of (3) minus (2), (4) minus (3), (6) minus (5).
- Shrinkage = gain on the old test minus gain on the new posts, with a bootstrap interval.
- Reading: "holds" if the primary interval is above 0. If it holds but shrinkage is above 0 with p < .05, the paper reports the new, smaller gain as the headline. If it does not hold, the claim is withdrawn.
- 100 old test posts are rescored with the new ones. If mean absolute difference from the stored scores is above .02 for any model, that model's scoring is treated as broken and fixed before labels are used.

## Run B. FineFake (new dataset, no training on it)
Question: does the choice between pattern and knowledge experts, and the label-free router, work on data that played no part in the design?
- Source: FineFake (Zhou et al.), labels flipped to fake = 1. Three groups, analysed separately: Snopes; social (Twitter + Reddit); news outlets (CNN, AP, CDC, NYT, Washington Post).
- Up to 1,000 posts per group, random seed 20261223, natural class ratio, no balancing. A group with fewer than 100 posts of either class is reported as descriptive only.
- Excluded: no readable image; empty text; normalised text or title overlap with any Fakeddit, Snopes or MediaEval post we used; repeated text; image hash within 4 bits of a training image.
- Text given to every model: the first 60 words of the text field. FineFake's own knowledge fields, comments, dates and authors are never used.
- Pattern expert: the published Fakeddit-trained base models, WITHOUT zero-shot Qwen-3B, combined by the published disagreement-aware gate, fitted on Fakeddit validation logits. The image-only and text-only heads were not saved, so they are refitted from the cached features with the same recipe. Knowledge expert: mean logit of Qwen2.5-VL-7B, Qwen2.5-14B and Qwen2.5-32B with the published prompts and NO web evidence.
- Reproduction check before any FineFake label is used: 100 old Fakeddit test posts through every pattern model (mean absolute difference at most .02) and 24 Snopes posts through every LLM (rank correlation above .9).
- Calibration: Platt scaling on Fakeddit test, Snopes-412 and MediaEval, as published. Nothing is refitted on FineFake.
- Systems: pattern only; knowledge only; plain average; label-free router (TRIAGE-U) with views pattern, knowledge, Qwen-3B; learned TRIAGE.
- Primary, per group: AUC of TRIAGE-U minus plain average. Secondary: TRIAGE-U minus the better single expert; knowledge minus pattern.
- Reading: the router claim is supported only if TRIAGE-U beats the plain average (Holm p < .05) in at least 2 of the 3 groups and is significantly worse in none. Otherwise the paper does not claim that label-free routing works, and reports which expert won in which group.

## Run C. MIMoE-FND (published 2025 multimodal method) on our split
Question: how does a recent method compare on the same 3,600 / 400 / 4,210 split?
- Authors' code (commit 002e7478), GossipCop (English) settings: batch 24, interaction lr 1e-6, beta 0.1, both thresholds 0.3. Only the data loader, seeding and model selection are ours, plus one fix in the baseline's favour: the released English loader divides CLIP images by 255 twice. Batches of 24 are accumulated in three parts to fit a T4.
- The released script picks the best epoch on its test set. We pick the epoch by accuracy on the 400 validation posts and score the test set once. Both the authors' decision threshold (share of real posts in training) and 0.5 are reported; validation accuracy picks the one in the main table.
- Up to 30 epochs, stop after 8 without improvement (never before epoch 14, because the encoders start training at epoch 11). Seeds 0, 1, 2.
- Primary: accuracy of our 4k stack minus MIMoE-FND, seed ensembles over seeds 0 to 2. Secondary: AUC; CLIP LoRA minus MIMoE-FND; Snopes and MediaEval AUC, no tuning.
- Reported whichever way it goes.

## Deviations
None so far.
