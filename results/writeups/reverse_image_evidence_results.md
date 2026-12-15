# Reverse image search evidence for the LLM verifier: results

The experiment ran on Kaggle (account A) on 2026-12-13. Yandex retrieval ran 08:58 to 13:33 UTC and LLM scoring 13:33 to 18:18 UTC. The analysis is `rev_analysis.py`, and the raw tables are `revimg/rev_table.csv` and `revimg/revleak_diag.csv`. Per-post scores are in `final_results_dec14/results/ev_*_{revimg,allrev,revimg_raw}.csv`. The protocol is identical to `evidence_retrieval_results.md`:
- same posts, prompt, verifiers and scoring;
- fake is the positive class;
- acc, P, R and F1 use the fixed 0.5 threshold;
- AUC CIs and ΔAUC CIs come from a 2,000-resample paired bootstrap (rng seed 0), with one-sided p;
- MediaEval also gets an event-cluster bootstrap (24 events).

## What was added

This is the piece the SNIFFER-style pipeline (Qi et al., CVPR 2024) has and we lacked: retrieval keyed on the **image itself**, not on its text or a caption.

- **Engine.** Yandex reverse image search, through PicImageSearch 3.12.11.
  - Each post's image was uploaded, resized to at most 1024 px JPEG, one query per unique image.
  - We kept the top 60 "sites containing this image" results: page title, snippet and URL.
- **Engines tried and dropped (8-image test from Kaggle).**
  - Bing visual search failed on every image ("BCID not found").
  - Google Lens returned 0 items.
  - Yandex matched 8/8.
- **Coverage.**
  - Snopes: 96.1% of 406 images got results.
  - MediaEval-EN: 300/300 (65 unique images).
  - Fakeddit: 375/375.
  - Mean of 36 to 45 pages per image.
- **Leak cleaning (same lists as the web evidence), plus one new filter.**
  - Drop fact-check and dataset domains.
  - Drop snippets containing verdict words.
  - New: drop the **source post**. That covers a URL containing the tweet or Reddit id, and any Twitter or Reddit page whose title has a token Jaccard of at least 0.5 with the post text.
  - A cross-encoder (ms-marco-MiniLM-L6) reranks against the claim, and the top 4 are kept.

| Code | Evidence given to the LLM |
|---|---|
| revimg_raw | reverse-image pages, unfiltered (leak upper bound) |
| revimg | reverse-image pages, cleaned |
| allrev | all_clean (wiki + web_clean + cap_clean) + revimg, pooled and reranked top-4 |

## Leakage of reverse image search (raw results)

| | Snopes | MediaEval | Fakeddit |
|---|---|---|---|
| Posts whose image search returns any fact-check page | **56.7%** | 25.7% | 2.1% |
| …returns snopes.com itself | **46.3%** | 13.0% | 0.0% |
| …returns the source post itself | 2.2% | **10.0%** | 2.1% |
| …returns a dataset or paper page | 3.9% | 0.3% | 2.9% |
| Mean verdict-word snippets per post (raw) | 0.87 | 1.06 | 0.14 |
| AUC of "number of fact-check hits" alone | .546 | **.671** | .497 |
| AUC of "number of verdict snippets" alone | .588 | **.688** | .508 |
| AUC of "number of pages with this image" alone | .533 | **.691** | .546 |
| Posts with clean reverse-image evidence left | 96.1% | 100% | 100% |

For comparison, text web search returned snopes.com for 78.6% of Snopes claims (leak AUC .751).

Reverse image search leaks less on Snopes. Snopes images are mostly generic stock photos, and many of them recur across unrelated pages.

On MediaEval it leaks more than text search did:
- a viral fake image is already covered by hoax sites (leadstories, snopes);
- the image's popularity (number of pages) alone gives AUC .69.

That last signal is not a verdict leak. It is a property of viral fakes. Still, it is a post-hoc signal that did not exist when the tweet was posted, so we treat it as a time-leak caveat.

## Main table (AUC first; acc / F1 / macro-F1 at threshold 0.5)

### Snopes (n = 406, 70.9% fake)

| Model | Evidence | AUC [95% CI] | ΔAUC vs none [CI], p | ΔAUC vs all_clean [CI], p | acc | F1 | mF1 |
|---|---|---|---|---|---|---|---|
| 14B | none | .755 | | | .709 | .828 | .446 |
| 14B | all_clean | .808 | | | .798 | .862 | .741 |
| 14B | revimg | .620 [.578, .663] | −.135 [−.194, −.073] | −.188 | .744 | .845 | .551 |
| 14B | revimg_raw | .668 | −.087 | −.140 | .732 | .837 | .542 |
| 14B | **allrev** | **.829 [.785, .871]** | +.074 [.019, .128], p=.005 | **+.020 [−.001, .043], p=.027** | .810 | .870 | .759 |
| 32B | none / all_clean | .789 / .818 | | | | | |
| 32B | **allrev** | **.838 [.793, .879]** | +.049 [.008, .096], p=.012 | +.020 [−.004, .047], p=.058 | .810 | .871 | .756 |
| VL-7B | none / all_clean | .671 / .779 | | | | | |
| VL-7B | revimg | .630 | −.041, p=.97 | −.149 | .732 | .834 | .565 |
| VL-7B | **allrev** | **.794 [.745, .842]** | **+.124 [.065, .185], p<.001** | +.015 [−.003, .038], p=.060 | .783 | .851 | .727 |
| 3-model ens | all_clean | .820 | | | .803 | .866 | .746 |
| 3-model ens | **allrev** | **.842 [.796, .886]** | | | **.815** | **.874** | **.763** |

### MediaEval-EN (n = 300, 65% fake, 24 events)

| Model | Evidence | AUC [CI] | ΔAUC vs none, p (event CI) | ΔAUC vs all_clean, p | acc | F1 | mF1 |
|---|---|---|---|---|---|---|---|
| 14B | none / all_clean | .538 / .596 | | | | | |
| 14B | revimg | .598 [.535, .661] | +.060, p=.028 (event [−.104, .209]) | +.001, p=.49 | .623 | .721 | .571 |
| 14B | revimg_raw | .608 | +.070, p=.012 | +.011, p=.37 | .637 | .733 | .581 |
| 14B | allrev | .583 | +.045, p=.085 | −.013, p=.84 | .593 | .695 | .542 |
| 32B | none / all_clean | .539 / .595 | | | | | |
| 32B | allrev | .573 | +.033, p=.12 | −.022, p=.95 | .570 | .688 | .499 |
| VL-7B | none / all_clean | .540 / .610 | | | | | |
| VL-7B | revimg | .565 | +.025, p=.15 | −.045, p=.94 | .573 | .648 | .553 |
| VL-7B | allrev | .545 | +.005, p=.43 | **−.065 [−.095, −.036]** | .560 | .645 | .533 |
| 3-model ens | all_clean / allrev | .630 / .583 | | | | | |

### Fakeddit (n = 375, 45% fake)

| Model | Evidence | AUC [CI] | ΔAUC vs none, p | ΔAUC vs all_clean [CI], p | acc | F1 | mF1 |
|---|---|---|---|---|---|---|---|
| 14B | none / all_clean | .612 / .662 | | | .448 / .605 | .617 / .643 | .313 / .601 |
| 14B | revimg | .644 | +.031, p=.18 | −.018, p=.75 | .560 | .668 | .508 |
| 14B | **allrev** | **.678 [.627, .729]** | +.066 [.005, .127], p=.014 | **+.016 [.002, .033], p=.017** | .619 | .649 | .616 |
| VL-7B | revimg / allrev | .678 / **.731** | (no VL baseline on Fakeddit) | | .584 / .653 | .659 / .686 | .563 / .650 |
| 14B+VL ens | allrev | .701 | | | .635 | .670 | .630 |

## Findings

1. **Reverse-image evidence alone is not a good knowledge source.**
   - On Snopes it hurts every model: 14B .755 → .620, VL-7B .671 → .630.
   - Even the leaky raw version hurts (.668).
   - Yandex returns pages that reuse the same stock photo, such as recipes and pharmacy pages, which pull the verifier off-topic. This is the same "retrieval quality > quantity" lesson as Wikipedia and caption search.
2. **As a complement to clean web evidence, it adds a small, consistent gain where the image is generic or reused.**
   - Snopes: allrev beats all_clean for all three verifiers, by +.020 (14B, p=.027), +.020 (32B, p=.058) and +.015 (VL-7B, p=.060).
   - The 3-model ensemble reaches **AUC .842, acc .815, F1 .874, macro-F1 .763**. That is the best zero-shot Snopes result in the project (previous .820).
   - Fakeddit 14B: +.016 over all_clean (p=.017, CI excludes 0). VL-7B with allrev reaches .731, the best LLM number on Fakeddit (pattern experts are still at .95).
   - The two-sided CIs on Snopes touch 0, so report this as "consistent but small".
3. **On MediaEval, image search gives information but no gain over text evidence.**
   - 14B with revimg alone (.598) matches all_clean (.596). Pooling the two does not add up (allrev .583), and for VL-7B it hurts (−.065, CI excludes 0).
   - The 4-passage budget is shared, so image pages push out the useful web snippets.
   - The event-cluster CIs are wide (24 events), and no MediaEval Δ is significant at the event level.
4. **Leakage is dataset-specific.**
   - Image search returns the fact-check article for 46% of Snopes posts (text search: 79%).
   - It returns the source tweet for 10% of MediaEval posts.
   - The cleaned conditions remove these. On MediaEval, raw and clean differ by only .010 AUC, so the clean gain there is not driven by leaked verdicts.

## Caveats

- **Single engine.** Yandex only, from Kaggle IPs on 2026-12-13. Results are a live snapshot and are not exactly reproducible. Store the raw JSONL (`data/evidence/*_revyandex_raw.jsonl`).
- **No date filtering.** Matches can postdate the post, as with the web evidence. The page-count signal on MediaEval (.69) is a time leak, not usable at posting time.
- **32B coverage.** The 32B ran allrev only, on Snopes and MediaEval. **VL-7B coverage.** On Fakeddit there is no none or all_clean baseline (not run on Dec 6), so no ΔAUC.
- **Subsets.** Same subsets as the web evidence: Snopes 406/412, MediaEval 300/627, Fakeddit 375/4210.

## Suggested paper text

**Method (TRIAGE knowledge branch, after the evidence-retrieval paragraph):**

> *Image-keyed retrieval.* Text queries cannot find re-used or out-of-context images, so we also query a reverse image search engine (Yandex, via PicImageSearch; Bing visual search and Google Lens returned no usable results from our compute environment) with each post's image and keep the titles and snippets of pages that contain the image. These pages pass the same leakage filters as the web evidence (fact-check and dataset domains, verdict words) plus a source-post filter that removes the post itself (its tweet or Reddit id in the URL, or a social-media page whose title near-duplicates the post). The cleaned image evidence is pooled with the text evidence and reranked by a cross-encoder; the verifier sees the top four passages.

**Results (in "Does retrieved evidence help the knowledge expert?"):**

> Reverse image search alone is a poor knowledge source: on Snopes, where many images are generic stock photos, it lowers the 14B verifier from .755 to .620 AUC, because pages that merely reuse the photo pull the model off-topic. Pooled with clean text evidence, however, it gives a small and consistent gain over text evidence alone for all three verifiers on Snopes (+.015 to +.020 AUC, one-sided p = .027–.060) and for the 14B verifier on Fakeddit (+.016, p = .017), and the three-verifier ensemble reaches .842 AUC (acc .815, F1 .874), our best zero-shot Snopes result. On MediaEval, image evidence alone matches text evidence (.598 vs .596) but pooling them does not help, and the event-level intervals are wide. Image search also leaks: it returns the Snopes article for 46% of Snopes images and the source tweet for 10% of MediaEval posts, and the number of pages carrying a MediaEval image alone predicts the label with AUC .69, a popularity signal that is not available at posting time. We therefore report only the filtered conditions as results.

**Table rows to add to the evidence table (Snopes AUC / MediaEval AUC, Δ vs no evidence):**

| Evidence | 14B | 32B | VL-7B | Ensemble |
|---|---|---|---|---|
| Reverse image, clean | .620 (−.135) / .598 (+.060) | – | .630 (−.041) / .565 (+.025) | – |
| Text + reverse image, clean (allrev) | **.829** (+.074) / .583 (+.045) | **.838** (+.049) / .573 (+.033) | **.794** (+.124) / .545 (+.005) | **.842** / .583 |
| Reverse image, raw (leaky) | .668 / .608 | – | – | – |

LaTeX rows (same column order as the existing evidence table: Snopes AUC, Δ, MediaEval AUC, Δ):
```
Reverse image (clean), 14B        & .620 & $-.135$ & .598 & $+.060$ \\
Text + reverse image, 14B         & \textbf{.829} & $+.074^{**}$ & .583 & $+.045$ \\
Text + reverse image, 32B         & \textbf{.838} & $+.049^{*}$  & .573 & $+.033$ \\
Text + reverse image, VL-7B       & .794 & $+.124^{***}$ & .545 & $+.005$ \\
Text + reverse image, 3-model ens & \textbf{.842} & --- & .583 & --- \\
```
Leakage table: add the column "reverse image" with these rows: fact-check hit 56.7 / 25.7 / 2.1%; snopes.com 46.3 / 13.0 / 0.0%; source post 2.2 / 10.0 / 2.1%.
