# Round 2 analysis (Dec 8)

## 1. Single Qwen-VL-LoRA: image resolution at test time (trained at 256*28*28 px)
| model | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|
| qvl3b_lora s0 | 0.881 | 0.889 | 0.834 | 0.861 | 0.949 | 0.638 | 0.635 |
| qvl3b_lora s1 | 0.878 | 0.889 | 0.826 | 0.857 | 0.948 | 0.624 | 0.632 |
| qvl3b_lora s2 | 0.877 | 0.881 | 0.836 | 0.858 | 0.946 | 0.635 | 0.652 |
| qvl3b_lora s3 | 0.876 | 0.865 | 0.852 | 0.858 | 0.943 | 0.644 | 0.652 |
| sc20000_qvl3b_lora s0 | 0.886 | 0.895 | 0.840 | 0.867 | 0.956 | 0.596 | 0.565 |
| sc20000_qvl3b_lora s1 | 0.890 | 0.903 | 0.840 | 0.871 | 0.955 | 0.592 | 0.556 |

## 2. 20k stacks (seeds 0-1)
- skip 20k stack + QVL(20k) TTA512: no common seeds
- skip 20k stack + QVL(20k) + QVL(20k)@512: no common seeds
- skip 20k stack + QVL(20k) TTA512 + QVL(4k) TTA512: no common seeds
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20k stack + QVL(20k)  [Dec 7 best] | [0, 1] | 0.908±0.001 | 0.918±0.003 | 0.870±0.002 | 0.893±0.000 | 0.966±0.000 | 0.910 | 0.923 | 0.895 | 0.967 | 0.596 | 0.641 | [0.15, 0.21, -0.06, 0.22, 0.42] |
| 20k stack + QVL(20k) + QVL(4k) | [0, 1] | 0.907±0.001 | 0.916±0.003 | 0.869±0.001 | 0.892±0.001 | 0.965±0.001 | 0.909 | 0.921 | 0.894 | 0.967 | 0.595 | 0.643 | [0.15, 0.21, -0.05, 0.22, 0.45, -0.03] |
| fusion20k + CLIP-L20k + QVL(20k) + QVL(4k) | [0, 1] | 0.908±0.001 | 0.919±0.006 | 0.868±0.005 | 0.893±0.000 | 0.966±0.000 | 0.909 | 0.920 | 0.894 | 0.967 | 0.569 | 0.630 | [0.14, 0.19, 0.47, -0.01] |

Paired bootstrap vs "20k stack + QVL(20k)  [Dec 7 best]" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):
- 20k stack + QVL(20k) + QVL(4k): acc -0.0012 (p=0.974) P -0.0022 (p=0.970) R -0.0005 (p=0.817) F1 -0.0013 (p=0.958) AUC -0.0001 (p=0.994) | McNemar p=0.18
- fusion20k + CLIP-L20k + QVL(20k) + QVL(4k): acc -0.0015 (p=0.784) P -0.0037 (p=0.916) R +0.0005 (p=0.465) F1 -0.0015 (p=0.731) AUC -0.0000 (p=0.528) | McNemar p=0.526

## 3. 4k stacks (seeds with all components)
- skip FULL + QVL(4k) TTA512: no common seeds
- skip FULL + QVL(4k) + QVL(4k)@512: no common seeds
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens P | ens F1 | ens AUC | Snopes AUC | Snopes acc | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL + QVL(4k)  [Dec 7 4k best] | [0, 1, 2, 3] | 0.898±0.002 | 0.900±0.008 | 0.865±0.005 | 0.882±0.002 | 0.960±0.001 | 0.901 | 0.907 | 0.886 | 0.961 | 0.638 | 0.513 | [0.25, 0.24, 0.02, 0.2, 0.27] |

Paired bootstrap vs "FULL + QVL(4k)  [Dec 7 4k best]" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):

## 4. Calibration (Fakeddit test; 15-bin ECE, Brier, NLL). Temperature/Platt fitted on each seed's 400 val posts
| model | raw acc | raw ECE | raw Brier | raw NLL | Platt acc | Platt ECE | Platt Brier | Platt NLL |
|---|---|---|---|---|---|---|---|---|
| qvl3b_lora s0 | 0.881 | 0.055 | 0.091 | 0.318 | 0.881 | 0.020 | 0.086 | 0.287 |
| qvl3b_lora s1 | 0.878 | 0.063 | 0.094 | 0.331 | 0.877 | 0.032 | 0.090 | 0.294 |
| qvl3b_lora s2 | 0.877 | 0.066 | 0.097 | 0.339 | 0.874 | 0.032 | 0.091 | 0.298 |
| qvl3b_lora s3 | 0.876 | 0.071 | 0.099 | 0.363 | 0.876 | 0.022 | 0.090 | 0.301 |
| sc20000_qvl3b_lora s0 | 0.886 | 0.028 | 0.082 | 0.270 | 0.885 | 0.025 | 0.081 | 0.268 |
| sc20000_qvl3b_lora s1 | 0.890 | 0.030 | 0.082 | 0.276 | 0.889 | 0.021 | 0.081 | 0.270 |
| sc20000_clipL s0 | 0.877 | 0.075 | 0.099 | 0.419 | 0.880 | 0.033 | 0.092 | 0.310 |
| sc20000_clipL s1 | 0.881 | 0.071 | 0.096 | 0.403 | 0.879 | 0.022 | 0.089 | 0.296 |
| sc20000_fusion_all_mlp s0 | 0.876 | 0.081 | 0.101 | 0.458 | 0.875 | 0.027 | 0.090 | 0.298 |
| sc20000_fusion_all_mlp s1 | 0.870 | 0.100 | 0.112 | 0.679 | 0.867 | 0.023 | 0.095 | 0.316 |
| sc20000_fusion_all_mlp s2 | 0.878 | 0.085 | 0.101 | 0.509 | 0.875 | 0.027 | 0.090 | 0.300 |
| sc20000_fusion_all_mlp s3 | 0.878 | 0.086 | 0.102 | 0.502 | 0.879 | 0.028 | 0.090 | 0.299 |
| sc20000_fusion_all_mlp s4 | 0.876 | 0.019 | 0.092 | 0.305 | 0.876 | 0.027 | 0.093 | 0.306 |
| stack: 20k stack + QVL(20k)  [Dec 7 best] s0 | 0.908 | 0.029 | 0.071 | 0.244 |  |  |  |  |
| stack: 20k stack + QVL(20k)  [Dec 7 best] s1 | 0.909 | 0.025 | 0.070 | 0.239 |  |  |  |  |
| stack: FULL + QVL(4k)  [Dec 7 4k best] s0 | 0.900 | 0.018 | 0.076 | 0.256 |  |  |  |  |
| stack: FULL + QVL(4k)  [Dec 7 4k best] s1 | 0.899 | 0.024 | 0.075 | 0.254 |  |  |  |  |
| stack: FULL + QVL(4k)  [Dec 7 4k best] s2 | 0.899 | 0.021 | 0.076 | 0.257 |  |  |  |  |
| stack: FULL + QVL(4k)  [Dec 7 4k best] s3 | 0.895 | 0.010 | 0.077 | 0.257 |  |  |  |  |

## 5. Decision threshold chosen on val (5-fold CV stack predictions on val, max val acc) vs 0.5
| stack | thr | acc | P | R | F1 |
|---|---|---|---|---|---|
| 20k stack + QVL(20k)  [Dec 7 best] | 0.525±0.035 | 0.907±0.001 | 0.920±0.007 | 0.865±0.010 | 0.892±0.002 |
| FULL + QVL(4k)  [Dec 7 4k best] | 0.497±0.087 | 0.897±0.001 | 0.900±0.013 | 0.863±0.016 | 0.881±0.002 |