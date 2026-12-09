#!/usr/bin/env bash
# Late-fusion stacks, the F1/precision tables, leave-one-input-out ablation and significance. CPU only.
set -euo pipefail
S=scripts/stacking
python $S/stack_siglip_lora.py               # stacks with SigLIP-LoRA (+ Qwen-3B), val-tuned threshold, seed ensembles
python $S/ablation_significance.py           # leave-one-input-out ablation, significance vs the reproduced baseline, errors
python $S/compute_all_f1.py                  # every run: acc / fake-class P,R,F1 / macro-F1 / AUC -> results/all_results_f1.csv
python $S/precision_operating_point.py       # precision at matched recall (comparison with the paper's precision)
python $S/disagreement_stack.py              # disagreement-aware stacking (DA-feat / DA-int / DA-gate)
