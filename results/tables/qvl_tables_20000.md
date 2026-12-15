## Qwen2.5-VL-3B LoRA fine-tune (Fakeddit) — single model and late-fusion stacks
seeds with Qwen-VL-LoRA outputs: [0, 1, 2, 3]
| model | acc | P | R | F1 | AUC | Snopes AUC | Snopes acc | ME AUC |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B LoRA s0 | 0.881 | 0.889 | 0.834 | 0.861 | 0.949 | 0.638 | 0.471 | 0.635 |
| Qwen2.5-VL-3B LoRA s1 | 0.878 | 0.889 | 0.826 | 0.857 | 0.948 | 0.624 | 0.471 | 0.632 |
| Qwen2.5-VL-3B LoRA s2 | 0.877 | 0.881 | 0.836 | 0.858 | 0.946 | 0.635 | 0.466 | 0.652 |
| Qwen2.5-VL-3B LoRA s3 | 0.876 | 0.865 | 0.852 | 0.858 | 0.943 | 0.644 | 0.447 | 0.652 |
| Qwen2.5-VL-3B zero-shot (claim_true) | 0.565 | 0.504 | 0.879 | 0.641 | 0.695 | 0.696 |  |  |

## 20000-post training set: Qwen-VL-LoRA seeds [0, 1, 2]
| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B LoRA (20000) s0 | 0.886 | 0.895 | 0.840 | 0.867 | 0.956 | 0.596 | 0.565 |
| Qwen2.5-VL-3B LoRA (20000) s1 | 0.890 | 0.903 | 0.840 | 0.871 | 0.955 | 0.592 | 0.556 |
| Qwen2.5-VL-3B LoRA (20000) s2 | 0.886 | 0.893 | 0.842 | 0.867 | 0.955 | 0.571 | 0.592 |
FULL stack used here: fusion_all_mlp + clipL_lora + deberta + Q3 (SigLIP-LoRA seeds available: [0])

### A. Current best stack vs + Qwen-VL-LoRA (seeds with all components)
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL (current best 4k stack) | [0, 1, 2] | 0.886±0.002 | 0.890±0.005 | 0.848±0.002 | 0.868±0.002 | 0.953±0.001 | 0.887 | 0.891 | 0.870 | 0.955 | 0.631 | 0.546 | [0.34, 0.28, 0.13, 0.38] |
| FULL + Qwen-VL-LoRA | [0, 1, 2] | 0.901±0.003 | 0.903±0.007 | 0.868±0.002 | 0.885±0.003 | 0.964±0.001 | 0.902 | 0.903 | 0.887 | 0.965 | 0.609 | 0.592 | [0.23, 0.17, -0.04, 0.15, 0.58] |
| FULL, Qwen zero-shot -> Qwen-VL-LoRA | [0, 1, 2] | 0.899±0.002 | 0.903±0.005 | 0.865±0.001 | 0.884±0.002 | 0.963±0.001 | 0.900 | 0.904 | 0.885 | 0.965 | 0.585 | 0.587 | [0.22, 0.16, -0.05, 0.62] |
| fusion + CLIP-L-LoRA + Qwen-VL-LoRA | [0, 1, 2] | 0.900±0.001 | 0.903±0.004 | 0.866±0.001 | 0.884±0.001 | 0.964±0.000 | 0.900 | 0.905 | 0.885 | 0.965 | 0.584 | 0.578 | [0.22, 0.16, 0.6] |

Paired bootstrap vs "FULL (current best 4k stack)" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- FULL + Qwen-VL-LoRA: acc +0.0147 (p=0.000) P +0.0116 (p=0.009) R +0.0237 (p=0.001) F1 +0.0179 (p=0.000) AUC +0.0104 (p=0.000) | McNemar p=1.01e-05
- FULL, Qwen zero-shot -> Qwen-VL-LoRA: acc +0.0131 (p=0.000) P +0.0125 (p=0.009) R +0.0184 (p=0.002) F1 +0.0156 (p=0.000) AUC +0.0102 (p=0.000) | McNemar p=0.000246
- fusion + CLIP-L-LoRA + Qwen-VL-LoRA: acc +0.0128 (p=0.000) P +0.0138 (p=0.006) R +0.0162 (p=0.004) F1 +0.0151 (p=0.000) AUC +0.0103 (p=0.000) | McNemar p=0.000291

### B. Cheaper stacks on every Qwen-VL-LoRA seed (fusion available for all seeds)
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fusion + Qwen zero-shot | [0, 1, 2] | 0.867±0.004 | 0.869±0.015 | 0.824±0.010 | 0.846±0.002 | 0.939±0.001 | 0.873 | 0.878 | 0.852 | 0.942 | 0.593 | 0.573 | [0.65, 0.33] |
| fusion + Qwen-VL-LoRA | [0, 1, 2] | 0.895±0.001 | 0.899±0.005 | 0.859±0.004 | 0.878±0.000 | 0.962±0.001 | 0.899 | 0.903 | 0.883 | 0.963 | 0.572 | 0.568 | [0.31, 0.66] |
| fusion + Qwen zero-shot + Qwen-VL-LoRA | [0, 1, 2] | 0.895±0.002 | 0.899±0.005 | 0.860±0.002 | 0.879±0.001 | 0.962±0.001 | 0.900 | 0.904 | 0.884 | 0.963 | 0.591 | 0.580 | [0.32, 0.12, 0.63] |

Paired bootstrap vs "fusion + Qwen zero-shot" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- fusion + Qwen-VL-LoRA: acc +0.0260 (p=0.000) P +0.0248 (p=0.000) R +0.0369 (p=0.000) F1 +0.0312 (p=0.000) AUC +0.0207 (p=0.000) | McNemar p=3.57e-10
- fusion + Qwen zero-shot + Qwen-VL-LoRA: acc +0.0267 (p=0.000) P +0.0259 (p=0.000) R +0.0374 (p=0.000) F1 +0.0320 (p=0.000) AUC +0.0206 (p=0.000) | McNemar p=2.96e-11

### Reference: FULL on all available seeds
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL (current best 4k stack) | [0, 1, 2, 3] | 0.887±0.002 | 0.888±0.006 | 0.852±0.009 | 0.869±0.003 | 0.953±0.001 | 0.887 | 0.886 | 0.870 | 0.955 | 0.634 | 0.559 | [0.34, 0.28, 0.13, 0.38] |

### C. 20000-post stacks (seeds with all components)
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot) | [0, 1, 2] | 0.900±0.003 | 0.910±0.003 | 0.858±0.006 | 0.883±0.004 | 0.961±0.002 | 0.904 | 0.917 | 0.888 | 0.964 | 0.608 | 0.637 | [0.19, 0.35, 0.07, 0.38] |
| 20k stack + Qwen-VL-LoRA(20k) | [0, 1, 2] | 0.906±0.003 | 0.914±0.006 | 0.870±0.002 | 0.891±0.004 | 0.966±0.001 | 0.910 | 0.920 | 0.895 | 0.968 | 0.594 | 0.646 | [0.13, 0.26, -0.04, 0.18, 0.46] |
| 20k stack + Qwen-VL-LoRA(4k) | [0, 1, 2] | 0.905±0.002 | 0.916±0.003 | 0.865±0.006 | 0.890±0.003 | 0.965±0.002 | 0.910 | 0.922 | 0.896 | 0.967 | 0.619 | 0.623 | [0.17, 0.27, 0.0, 0.23, 0.24] |
| 20k stack, Qwen zero-shot -> Qwen-VL-LoRA(20k) | [0, 1, 2] | 0.905±0.002 | 0.913±0.005 | 0.869±0.004 | 0.890±0.002 | 0.966±0.001 | 0.910 | 0.921 | 0.895 | 0.968 | 0.568 | 0.631 | [0.13, 0.25, -0.05, 0.52] |
| fusion20k + CLIP-L20k + Qwen-VL-LoRA(20k) | [0, 1, 2] | 0.906±0.002 | 0.916±0.007 | 0.869±0.003 | 0.891±0.002 | 0.967±0.001 | 0.910 | 0.919 | 0.895 | 0.968 | 0.570 | 0.638 | [0.13, 0.24, 0.5] |

Paired bootstrap vs "20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot)" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- 20k stack + Qwen-VL-LoRA(20k): acc +0.0054 (p=0.026) P +0.0034 (p=0.181) R +0.0096 (p=0.024) F1 +0.0067 (p=0.022) AUC +0.0047 (p=0.000) | McNemar p=0.0487
- 20k stack + Qwen-VL-LoRA(4k): acc +0.0061 (p=0.007) P +0.0045 (p=0.097) R +0.0101 (p=0.010) F1 +0.0074 (p=0.005) AUC +0.0039 (p=0.000) | McNemar p=0.012
- 20k stack, Qwen zero-shot -> Qwen-VL-LoRA(20k): acc +0.0059 (p=0.022) P +0.0035 (p=0.207) R +0.0107 (p=0.016) F1 +0.0073 (p=0.016) AUC +0.0046 (p=0.000) | McNemar p=0.0459
- fusion20k + CLIP-L20k + Qwen-VL-LoRA(20k): acc +0.0054 (p=0.037) P +0.0020 (p=0.322) R +0.0112 (p=0.015) F1 +0.0069 (p=0.031) AUC +0.0045 (p=0.000) | McNemar p=0.075