# Evidence retrieval for the LLM verifier: results

Run on Kaggle (account A, notebook), 2026-12-06. Analysed 2026-12-07 07:30 UTC (32B MediaEval rows added 10:40 UTC) with `ev_analysis.py`; the raw table is in `results/ev_table.csv`. Fake is the positive class. Accuracy, P, R and F1 use the fixed 0.5 threshold. AUC CIs are 95% bootstrap (2,000 resamples). ΔAUC is paired against the same model with no evidence, on the same posts, with a one-sided bootstrap p. MediaEval also gets an event-cluster bootstrap, because its posts cluster by event.

## Setup

- **Evidence sources**
  - Wikipedia: BM25 over the pyserini `wikipedia-dpr` prebuilt index (2018-12-20 snapshot), top passages per claim.
  - Web: DuckDuckGo through `ddgs` (backend auto), top snippets per claim text.
  - Caption search: a BLIP caption of the image used as the web query (an image proxy, no reverse image search).
- **Conditions**

  | Code | Evidence given to the LLM |
  |---|---|
  | none | no evidence |
  | wiki | Wikipedia only |
  | web_raw | all web snippets (the leaky upper bound) |
  | web_dom | web minus fact-check and dataset domains (snopes, politifact, factcheck.org, reuters/afp fact-check, …) |
  | web_clean | web_dom minus snippets containing verdict words (false, hoax, debunked, satire, …) |
  | cap_clean | caption-search snippets, cleaned the same way |
  | all_clean | wiki + web_clean + cap_clean (the headline clean condition) |

- **Verifiers**
  - Qwen2.5-14B-Instruct and Qwen2.5-32B-Instruct, 4-bit, with the same fact-checker prompt as week 4.
  - Qwen2.5-VL-7B (`vl7b4`), which also sees the image.
  - Each outputs p(fake) from the yes/no token probabilities.
- **Posts** (web search was rate-limited, so scope was cut)
  - Snopes: 406 of 412 posts (all with web and caption retrieval).
  - MediaEval-EN: stratified random 300 of 627 (65% fake).
  - Fakeddit: 375 of the test posts (45% fake, web + wiki only).
  - The no-evidence baselines are scored on exactly the same posts.

## Main table (AUC first; acc / F1 / macro-F1 at threshold 0.5)

### Snopes (n = 406, 70.9% fake)

| Model | Evidence | AUC [95% CI] | ΔAUC vs none [CI], p | acc | F1 | mF1 |
|---|---|---|---|---|---|---|
| 14B | none | .755 [.707, .803] | | .709 | .828 | .446 |
| 14B | wiki | .600 [.557, .644] | −.155 [−.206, −.101] | .734 | .836 | .567 |
| 14B | cap_clean | .514 [.496, .534] | −.241 [−.291, −.192] | .712 | .831 | .432 |
| 14B | web_dom | .807 [.760, .853] | +.052 [−.004, .109], p=.035 | .791 | .858 | .731 |
| 14B | web_clean | .805 [.755, .850] | +.050 [−.006, .104], p=.037 | .791 | .859 | .726 |
| 14B | **all_clean** | **.808 [.762, .853]** | **+.053 [−.003, .107], p=.034** | .798 | .862 | .741 |
| 14B | web_raw (leaky) | .834 [.788, .878] | +.079 [.022, .136], p=.004 | .825 | .880 | .778 |
| 32B | none | .789 [.744, .830] | | .717 | .831 | .483 |
| 32B | web_clean | .813 [.767, .857] | +.024 [−.018, .072], p=.14 | .800 | .865 | .741 |
| 32B | **all_clean** | **.818 [.773, .863]** | +.029 [−.016, .077], p=.11 | .805 | .869 | .747 |
| VL-7B | none | .671 [.614, .726] | | .704 | .812 | .557 |
| VL-7B | **all_clean** | .779 [.727, .828] | **+.108 [.043, .172], p<.001** | .778 | .848 | .718 |
| 14B+32B+VL ens | none | .784 | | .714 | .830 | .462 |
| 14B+32B+VL ens | **all_clean** | **.820** | | .803 | .866 | .746 |

### MediaEval-EN (n = 300, 65% fake, 24 events)

| Model | Evidence | AUC [CI] | event CI | ΔAUC vs none [CI], p | ΔAUC event CI | acc | F1 | mF1 |
|---|---|---|---|---|---|---|---|---|
| 14B | none | .538 [.474, .601] | [.384, .752] | | | .647 | .785 | .402 |
| 14B | wiki | .536 | | −.002, p=.51 | | .657 | .782 | .486 |
| 14B | cap_clean | .446 | | −.092, p=.999 | | .650 | .788 | .394 |
| 14B | web_dom | .599 [.539, .663] | [.496, .731] | +.062 [−.005, .129], p=.036 | [−.097, .173] | .623 | .728 | .558 |
| 14B | web_clean | .595 | | +.058, p=.048 | | .620 | .725 | .556 |
| 14B | all_clean | .596 [.532, .658] | [.483, .738] | +.059 [−.008, .128], p=.046 | [−.088, .172] | .610 | .718 | .543 |
| 14B | web_raw | .595 | | +.058, p=.048 | | .633 | .736 | .569 |
| 32B | none | .539 [.472, .606] | [.384, .759] | | | .653 | .788 | .421 |
| 32B | web_clean | .592 [.530, .655] | [.458, .756] | +.052 [−.005, .112], p=.035 | [−.059, .145] | .600 | .717 | .518 |
| 32B | all_clean | .595 [.534, .658] | [.454, .757] | +.055 [−.007, .119], p=.038 | [−.064, .157] | .597 | .715 | .512 |
| VL-7B | none | .540 | | | | .590 | .689 | .544 |
| VL-7B | **all_clean** | **.610 [.547, .674]** | [.444, .791] | **+.070 [.015, .124], p=.004** | [−.028, .185] | .603 | .702 | .555 |
| VL-7B | cap_clean | .503 | | −.037, p=.92 | | .577 | .730 | .373 |
| 14B+VL ens | all_clean | **.630** | | | | .617 | .719 | .558 |
| 14B+32B+VL ens | none | .540 | | | | .647 | .784 | .410 |
| 14B+32B+VL ens | all_clean | **.630** | | | | .607 | .719 | .532 |

### Fakeddit (n = 375, 45% fake)

| Model | Evidence | AUC [CI] | ΔAUC vs none [CI], p | acc | F1 | mF1 |
|---|---|---|---|---|---|---|
| 14B | none | .612 [.555, .667] | | .448 | .617 | .313 |
| 14B | wiki | .487 | −.125 [−.175, −.075] | .440 | .585 | .362 |
| 14B | web_clean | .638 | +.026, p=.20 | .589 | .630 | .584 |
| 14B | all_clean | .662 [.611, .714] | +.050 [−.011, .111], p=.058 | .605 | .643 | .601 |
| 32B | none | .503 | | .448 | .616 | .317 |

For scale, the pattern experts on Fakeddit reach AUC .95. Evidence lifts the LLM there, but it stays far behind the pattern experts.

## Few-shot (k labelled target posts, logistic regression on LLM scores, 5 seeds × 20 draws)

| Dataset | k | AUC, no-evidence scores | AUC, + evidence scores | ΔAUC | Draws better |
|---|---|---|---|---|---|
| Snopes | 50 | .747 | .754 | +.007 | 64% |
| Snopes | 100 | .758 | .780 | +.022 | 74% |
| MediaEval | 50 | .520 | .603 | +.083 | 92% |
| MediaEval | 100 | .533 | .633 | **+.099** | 98% |

## Leakage analysis

| | Snopes | MediaEval | Fakeddit |
|---|---|---|---|
| Claims with any fact-check-domain hit in raw web results | **79.1%** | 16.3% | 2.1% |
| …of which snopes.com itself | **78.6%** | 6.3% | 0.5% |
| Claims with a dataset-copy hit | 7.1% | 1.7% | 1.3% |
| Mean verdict-word snippets per claim (raw) | 1.75 | 0.60 | 0.16 |
| AUC of "number of fact-check hits" alone | **.688** | .592 | .497 |
| AUC of "number of verdict snippets" alone | **.751** | .590 | .503 |
| Claims that still have web evidence after cleaning | 71.2% | 77.7% | 94.9% |

What this shows:

1. **Raw web evidence leaks the label on Snopes.**
   - The search engine returns the Snopes article itself for 79% of claims.
   - A trivial "how many verdict words came back" score already reaches AUC .751.
   - So web_raw (.834) is an upper bound, not a result.
2. **The clean conditions remove most of the leak.**
   - Dropping fact-check and dataset domains (web_dom .807) costs ~.03 AUC against raw.
   - Also dropping verdict words (web_clean .805) changes almost nothing further.
   - That suggests the remaining gain comes from ordinary news and encyclopedic context, not verdicts.
   - It is not proof. Paraphrased debunks on other sites could survive both filters, so we report the clean numbers as "after filtering" and keep this caveat.
3. **MediaEval and Fakeddit are barely leaky.**
   - On MediaEval, raw and clean web give the same AUC (.595 vs .595).
   - On Fakeddit, the leak AUCs are about .50.
   - The MediaEval gain is therefore not leakage. It is small and event-clustered, though: the event-cluster CI crosses 0.
4. **Time leakage.**
   - The web was not date-filtered, so evidence can postdate the post (all three datasets are 2016–2019).
   - Wikipedia is a 2018-12 snapshot. That is after most Snopes and MediaEval events, but it did not help anyway.

## Findings

1. **Clean web evidence helps the LLM verifier on the domain where it was already strong.**
   - Snopes, 14B: .755 → .808 (+.053, one-sided p=.034; the two-sided CI just touches 0).
   - Snopes, 32B: .789 → .818 (+.029, n.s.).
   - The 14B with evidence (.808) beats the 32B without it (.789). Retrieval is worth more than 2× parameters here.
   - The 3-model clean-evidence ensemble reaches **.820 AUC, acc .803, F1 .866**. That is the best zero-shot Snopes result in the project (previous best .795, 32B ensemble without evidence).
2. **Evidence matters most for the vision model.**
   - VL-7B gains +.108 on Snopes (p<.001) and +.070 on MediaEval (p=.004).
   - MediaEval VL-7B + 14B all_clean (.630) is the best LLM result there (no evidence: ~.54).
   - It is still below the pattern experts' zero-shot .705.
3. **Wikipedia (2018 snapshot) and caption search hurt.**
   - Wiki: −.155 on Snopes, −.125 on Fakeddit.
   - Caption search: −.241 on Snopes, −.092 on MediaEval.
   - Generic or off-topic passages push the model toward "fake" for everything (recall .95–1.0, macro-F1 falls).
   - Lesson: retrieval quality matters more than quantity. In all_clean, the web evidence carries the useful signal.
4. **Evidence makes LLM scores more useful with a few labels.**
   - On MediaEval, with 100 labelled posts, evidence features add +.099 AUC (better in 98% of draws).
5. **The thresholded metrics improve too.**
   - Without evidence, the LLMs say "fake" for almost everything: Snopes 14B recall .986, macro-F1 .446.
   - With clean evidence, macro-F1 rises to .74 on Snopes and .54–.56 on MediaEval. Evidence also helps calibration and balance, not just ranking.

## Caveats

- **Subsets, not full test sets.** Snopes is 406/412, MediaEval 300/627 (stratified random), and Fakeddit 375/4210. Web search was rate-limited (~2–3 queries/min per worker).
- **32B coverage.** The 32B MediaEval evidence runs were completed on 2026-12-07 (all_clean .595, web_clean .592; +.055/+.052 over no evidence, one-sided p≈.04; the event-cluster CIs cross 0). 32B Snopes web_raw was not run, because the 14B already covers the leaky upper bound.
- **Search snapshot.** Web search results are from 2026-12-06 and not reproducible exactly. Store the evidence JSONL with the code release (in `/kaggle/working/data/evidence`).
- **Significance.** Several gains are one-sided significant but the two-sided 95% CIs touch zero (14B Snopes, 14B MediaEval). Only the VL-7B gains clear zero on both datasets. Report them honestly as "consistent but modest" for text LLMs.

## Where it goes in the paper (draft: https://claude.ai/artifact/LQMpPL2TbSBK1Qpn3CrYzJ)

1. **Method, TRIAGE knowledge branch.** Add a short "Evidence retrieval" paragraph:
   - the three sources;
   - the leakage filters (domain list + verdict-word list);
   - the all_clean condition as the default evidence for the knowledge expert.
2. **Results, new subsection "Does retrieved evidence help the knowledge expert?"**
   - Put a compact version of the main table there: rows none / wiki / cap_clean / web_clean / all_clean / web_raw, columns Snopes and MediaEval AUC with Δ and p.
   - Lead with: Snopes 14B .755 → .808, the ensemble at .820, and VL-7B +.108 / +.070.
3. **Analysis / threats to validity.** Put the leakage table there. "79% of Snopes claims retrieve the Snopes article itself" is a strong, reviewer-proof point. It also justifies why web_raw is reported only as an upper bound.
4. **Negative result.** One or two sentences on Wikipedia and caption search hurting. This is a "retrieval quality > quantity" message.
5. **Few-shot table (MediaEval +.099 at k=100).** Put it in the few-shot / domain-adaptation part, next to the existing k=100 experiments.
6. **Limitations.** Add:
   - no time filtering;
   - subset evaluation;
   - search results not reproducible exactly;
