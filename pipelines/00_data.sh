#!/usr/bin/env bash
# Build every clean table and split. CPU only. Run from the repository root.
set -euo pipefail
python scripts/data/prepare_data.py          # Fakeddit subset + Snopes (figshare, md5-checked) + splits.json
python scripts/data/prepare_mediaeval.py     # MediaEval 2016 test set (GitHub, MKLab-ITI/image-verification-corpus)
# Optional, only for the scaling curve / 20k runs (downloads the full Fakeddit TSVs and ~16k images; several hours):
# python scripts/data/prepare_fakeddit20k.py
