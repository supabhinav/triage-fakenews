Split / id files from the paper runs go here (ids and labels only). See ../README.md.

- `mediaeval_ids.csv`: the 868 MediaEval 2016 test posts kept after cleaning (`en` = 1 marks the 627-post English
  evaluation set), with label, event and language. Regenerated and checked on 2026-12-09
  (`prepare_mediaeval.py` prints ids md5 `fbd011498260a848aba0987703608a3b`).
- `splits.json`: Fakeddit test ids, the full 4,000-post training pool and the seed 0-4 train / validation ids of the paper runs.
- `snopes_ids.csv`: the 412 Snopes claims used, with label (1 = fake).
