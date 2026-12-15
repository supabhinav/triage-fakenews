## Qwen2.5-VL-3B LoRA fine-tune (Fakeddit) — single model and late-fusion stacks
seeds with Qwen-VL-LoRA outputs: [0, 1, 2, 3]
| model | acc | P | R | F1 | AUC | Snopes AUC | Snopes acc | ME AUC |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B LoRA s0 | 0.881 | 0.889 | 0.834 | 0.861 | 0.949 | 0.638 | 0.471 | 0.635 |
| Qwen2.5-VL-3B LoRA s1 | 0.878 | 0.889 | 0.826 | 0.857 | 0.948 | 0.624 | 0.471 | 0.632 |
| Qwen2.5-VL-3B LoRA s2 | 0.877 | 0.881 | 0.836 | 0.858 | 0.946 | 0.635 | 0.466 | 0.652 |
| Qwen2.5-VL-3B LoRA s3 | 0.876 | 0.865 | 0.852 | 0.858 | 0.943 | 0.644 | 0.447 | 0.652 |
| Qwen2.5-VL-3B zero-shot (claim_true) | 0.565 | 0.504 | 0.879 | 0.641 | 0.695 | 0.696 |  |  |
FULL stack used here: fusion_all_mlp + clipL_lora + deberta + Q3 (SigLIP-LoRA seeds available: [0])

### A. Current best stack vs + Qwen-VL-LoRA (seeds with all components)
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL (current best 4k stack) | [0, 1, 2, 3] | 0.887±0.002 | 0.888±0.006 | 0.852±0.009 | 0.869±0.003 | 0.953±0.001 | 0.887 | 0.886 | 0.870 | 0.955 | 0.634 | 0.559 | [0.34, 0.28, 0.13, 0.38] |
| FULL + Qwen-VL-LoRA | [0, 1, 2, 3] | 0.898±0.002 | 0.900±0.008 | 0.865±0.005 | 0.882±0.002 | 0.960±0.001 | 0.901 | 0.907 | 0.886 | 0.961 | 0.638 | 0.513 | [0.25, 0.24, 0.02, 0.2, 0.27] |
| FULL, Qwen zero-shot -> Qwen-VL-LoRA | [0, 1, 2, 3] | 0.896±0.001 | 0.902±0.009 | 0.858±0.008 | 0.879±0.001 | 0.959±0.001 | 0.898 | 0.902 | 0.882 | 0.960 | 0.613 | 0.507 | [0.25, 0.23, 0.02, 0.32] |
| fusion + CLIP-L-LoRA + Qwen-VL-LoRA | [0, 1, 2, 3] | 0.896±0.002 | 0.901±0.011 | 0.859±0.009 | 0.879±0.001 | 0.959±0.001 | 0.897 | 0.902 | 0.881 | 0.960 | 0.613 | 0.508 | [0.25, 0.24, 0.32] |

Paired bootstrap vs "FULL (current best 4k stack)" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- FULL + Qwen-VL-LoRA: acc +0.0140 (p=0.000) P +0.0207 (p=0.000) R +0.0109 (p=0.025) F1 +0.0156 (p=0.000) AUC +0.0062 (p=0.000) | McNemar p=2.84e-06
- FULL, Qwen zero-shot -> Qwen-VL-LoRA: acc +0.0107 (p=0.000) P +0.0163 (p=0.000) R +0.0076 (p=0.092) F1 +0.0118 (p=0.001) AUC +0.0057 (p=0.000) | McNemar p=0.00131
- fusion + CLIP-L-LoRA + Qwen-VL-LoRA: acc +0.0097 (p=0.002) P +0.0165 (p=0.000) R +0.0049 (p=0.192) F1 +0.0104 (p=0.005) AUC +0.0056 (p=0.000) | McNemar p=0.00351

### B. Cheaper stacks on every Qwen-VL-LoRA seed (fusion available for all seeds)
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fusion + Qwen zero-shot | [0, 1, 2, 3] | 0.868±0.003 | 0.867±0.012 | 0.827±0.011 | 0.847±0.003 | 0.939±0.001 | 0.873 | 0.875 | 0.852 | 0.942 | 0.591 | 0.575 | [0.65, 0.33] |
| fusion + Qwen-VL-LoRA | [0, 1, 2, 3] | 0.891±0.001 | 0.897±0.010 | 0.851±0.011 | 0.873±0.002 | 0.956±0.001 | 0.892 | 0.899 | 0.875 | 0.957 | 0.598 | 0.494 | [0.36, 0.36] |
| fusion + Qwen zero-shot + Qwen-VL-LoRA | [0, 1, 2, 3] | 0.892±0.001 | 0.898±0.010 | 0.853±0.011 | 0.875±0.002 | 0.956±0.001 | 0.892 | 0.897 | 0.875 | 0.957 | 0.614 | 0.510 | [0.37, 0.12, 0.33] |

Paired bootstrap vs "fusion + Qwen zero-shot" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- fusion + Qwen-VL-LoRA: acc +0.0198 (p=0.000) P +0.0236 (p=0.000) R +0.0224 (p=0.001) F1 +0.0230 (p=0.000) AUC +0.0157 (p=0.000) | McNemar p=1.4e-07
- fusion + Qwen zero-shot + Qwen-VL-LoRA: acc +0.0196 (p=0.000) P +0.0222 (p=0.000) R +0.0234 (p=0.001) F1 +0.0229 (p=0.000) AUC +0.0158 (p=0.000) | McNemar p=1.01e-07

### Reference: FULL on all available seeds
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL (current best 4k stack) | [0, 1, 2, 3] | 0.887±0.002 | 0.888±0.006 | 0.852±0.009 | 0.869±0.003 | 0.953±0.001 | 0.887 | 0.886 | 0.870 | 0.955 | 0.634 | 0.559 | [0.34, 0.28, 0.13, 0.38] |