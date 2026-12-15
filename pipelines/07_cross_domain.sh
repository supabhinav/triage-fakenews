#!/usr/bin/env bash
# MediaEval 2016 (third dataset) zero-shot transfer and the mixed-domain fine-tune. Needs 01-03.
set -euo pipefail
python scripts/cross_domain/mediaeval_analysis.py
S=scripts/pattern_experts
for p in "0 1" "2 3"; do set -- $p
  QVL_TAG=qvl3b_xd100_lora QVL_XD=100 QVL_EP=2 CUDA_VISIBLE_DEVICES=0 python $S/qvl_lora.py $1 & \
  QVL_TAG=qvl3b_xd100_lora QVL_XD=100 QVL_EP=2 CUDA_VISIBLE_DEVICES=1 python $S/qvl_lora.py $2 & wait
done
python scripts/cross_domain/mixed_domain_analysis.py
# event-disjoint variant (xdev): MediaEval training posts only from even-indexed events, scored on unseen (odd) events
QVL_TAG=qvl3b_xdev_lora QVL_XD=100 QVL_XDEV=1 QVL_EP=2 MAX_MIN=150 CUDA_VISIBLE_DEVICES=0 python $S/qvl_lora.py 0 & \
QVL_TAG=qvl3b_xdev_lora QVL_XD=100 QVL_XDEV=1 QVL_EP=2 MAX_MIN=150 CUDA_VISIBLE_DEVICES=1 python $S/qvl_lora.py 1 & wait
python scripts/cross_domain/xd_disjoint.py      # image-/event-disjoint leakage check of the mixed-domain gain -> results/xd_disjoint.csv|md
