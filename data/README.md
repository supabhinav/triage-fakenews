# Data

No dataset, image or post text is redistributed here. Every table is rebuilt from the public sources by the scripts in
`scripts/data/`, and the split files below make the exact train / validation / test partition checkable.

| Dataset | Source | Script | Rows used | Fake share |
|---|---|---|---|---|
| Fakeddit subset (base paper) | figshare files 54151397 (md5 `ff15f064…a748`) | `prepare_data.py` | 4,000 train + 4,210 test | 42.7% / 44.2% |
| Snopes "medical" (base paper) | figshare file 53432579 (md5 `d9a8d701…75b0`) | `prepare_data.py` | 412 claims | 70.9% |
| MediaEval 2016 VMU test set | github.com/MKLab-ITI/image-verification-corpus | `prepare_mediaeval.py` | 627 English posts (24 events) | 65.1% |
| Fakeddit full (scaling only) | Nakamura et al. 2020, `multimodal_train.tsv` | `prepare_fakeddit20k.py` | +16,400 posts | matched to 4k |

## Labels
Label 1 = fake everywhere.
- **Fakeddit subset**: the authors' jsonl answer "Yes" → 1.
- **Snopes**: `snopes_label_mapping.csv`. Mixture / Unproven / Outdated are dropped (412 rows remain).
  The resulting test set is 70.9% fake, so always predicting "fake" already scores 0.709 accuracy.
- **MediaEval**: corpus label `fake` → 1 (the corpus counts humour as fake). Video posts are dropped, URLs stripped,
  near-duplicates removed on normalised text; the primary evaluation set is the English posts (lingua 2.2.0).

## Splits (`splits/`)
- `test` = the authors' validation file (4,210 posts), identical for every run.
- seeds 0-4: stratified 3,600 train / 400 validation from the authors' 4,000 training posts
  (`sklearn.model_selection.train_test_split(test_size=400, stratify=label, random_state=seed)`); `train_full` = all 4,000.
- `scale_splits.json` (scaling curve): nested training sets of 1k / 2k / 3.6k / 10k / 20k per seed. Because the extra
  posts depend on which Reddit image URLs were still online, the id list (`fd20k_ids.csv`) is released instead of
  being regenerated.

`prepare_data.py` rebuilds `splits.json` deterministically and, if `data/splits/splits.json` is present, prints whether
the two are identical. Included now: `splits.json`,
`mediaeval_ids.csv`, `snopes_ids.csv`. Still to be added from the paper runs: `scale_splits.json`, `fd20k_ids.csv` (ids and labels only).
