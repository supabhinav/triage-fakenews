## Fusion heads (Fakeddit test 4210; Snopes 412 and MediaEval-EN zero-shot; frozen CLIP B/32 + SigLIP features)
| head | seeds | acc | P | R | F1 | AUC | Snopes AUC | ME AUC |
|---|---|---|---|---|---|---|---|---|
| concat + MLP (all+MLP) | 5 | 0.855±0.003 | 0.860±0.002 | 0.803±0.009 | 0.831±0.005 | 0.930±0.003 | 0.539 | 0.659 |
| gated ICG (+cap+OCR+cons) | 5 | 0.854±0.004 | 0.858±0.006 | 0.803±0.013 | 0.830±0.006 | 0.928±0.004 | 0.539 | 0.637 |
| concat + consistency | 5 | 0.863±0.002 | 0.867±0.003 | 0.814±0.003 | 0.840±0.002 | 0.935±0.002 | 0.545 | 0.665 |
| cross-attention | 5 | 0.850±0.005 | 0.859±0.009 | 0.793±0.023 | 0.824±0.009 | 0.925±0.003 | 0.542 | 0.637 |
| bilinear (MFB) | 5 | 0.844±0.005 | 0.860±0.006 | 0.773±0.010 | 0.814±0.007 | 0.918±0.004 | 0.545 | 0.605 |
| cross-attention + consistency | 5 | 0.852±0.003 | 0.863±0.014 | 0.792±0.020 | 0.826±0.006 | 0.926±0.001 | 0.549 | 0.654 |
| bilinear (MFB) + consistency | 5 | 0.847±0.006 | 0.859±0.006 | 0.782±0.010 | 0.819±0.008 | 0.920±0.005 | 0.554 | 0.585 |

Paired bootstrap (seed ensembles) vs concat + MLP:
- gated ICG (+cap+OCR+cons): acc -0.0007 (p=0.579) P +0.0011 (p=0.411) R -0.0031 (p=0.722) F1 -0.0012 (p=0.603) AUC -0.0018 (p=0.836) | McNemar p=0.896
- concat + consistency: acc +0.0026 (p=0.102) P +0.0030 (p=0.141) R +0.0032 (p=0.202) F1 +0.0031 (p=0.103) AUC +0.0029 (p=0.000) | McNemar p=0.248
- cross-attention: acc -0.0028 (p=0.863) P -0.0009 (p=0.590) R -0.0065 (p=0.918) F1 -0.0039 (p=0.877) AUC -0.0044 (p=1.000) | McNemar p=0.346
- bilinear (MFB): acc -0.0156 (p=0.998) P -0.0054 (p=0.772) R -0.0349 (p=1.000) F1 -0.0215 (p=1.000) AUC -0.0118 (p=1.000) | McNemar p=0.00315
- cross-attention + consistency: acc -0.0019 (p=0.776) P +0.0003 (p=0.469) R -0.0053 (p=0.880) F1 -0.0027 (p=0.804) AUC -0.0012 (p=0.892) | McNemar p=0.53
- bilinear (MFB) + consistency: acc -0.0087 (p=0.962) P -0.0025 (p=0.632) R -0.0199 (p=0.993) F1 -0.0120 (p=0.980) AUC -0.0102 (p=1.000) | McNemar p=0.1
- cross-attention + consistency vs concat + consistency: acc -0.0045 (p=0.968) P -0.0027 (p=0.789) R -0.0085 (p=0.975) F1 -0.0059 (p=0.971) AUC -0.0042 (p=1.000) | McNemar p=0.101
- bilinear (MFB) + consistency vs concat + consistency: acc -0.0113 (p=0.993) P -0.0055 (p=0.779) R -0.0231 (p=1.000) F1 -0.0151 (p=0.997) AUC -0.0131 (p=1.000) | McNemar p=0.0266

Seeds per component: {'fusion_all_mlp': [0, 1, 2, 3, 4], 'siglip_lora': [0], 'clipL_lora': [0, 1, 2, 3], 'deberta': [0, 1, 2, 3], 'qvl3b_lora': [0, 1, 2, 3]}

## Late-fusion stacks (per-seed LR on val logits); FULL = fusion_all_mlp + clipL_lora + deberta + Q3
| stack | seeds | acc | P | R | F1 | AUC | ens acc | ens F1 | Snopes AUC | LR weights |
|---|---|---|---|---|---|---|---|---|---|---|
| FULL | [0, 1, 2, 3] | 0.887±0.002 | 0.888±0.006 | 0.852±0.009 | 0.869±0.003 | 0.953±0.001 | 0.887 | 0.870 | 0.634 | [0.34, 0.28, 0.13, 0.38] |
| FULL, fusion -> cross-attention | [0, 1, 2, 3] | 0.885±0.003 | 0.887±0.006 | 0.848±0.009 | 0.867±0.003 | 0.952±0.002 | 0.886 | 0.869 | 0.638 | [0.19, 0.31, 0.14, 0.4] |
| FULL, fusion -> bilinear | [0, 1, 2, 3] | 0.886±0.003 | 0.886±0.011 | 0.852±0.007 | 0.868±0.003 | 0.953±0.002 | 0.888 | 0.870 | 0.655 | [0.44, 0.38, 0.13, 0.35] |
| FULL + cross-attention head | [0, 1, 2, 3] | 0.886±0.003 | 0.887±0.004 | 0.850±0.010 | 0.868±0.004 | 0.952±0.002 | 0.889 | 0.872 | 0.633 | [0.3, 0.28, 0.13, 0.38, 0.03] |
| FULL + bilinear head | [0, 1, 2, 3] | 0.887±0.001 | 0.886±0.009 | 0.854±0.008 | 0.869±0.001 | 0.953±0.003 | 0.890 | 0.873 | 0.633 | [0.26, 0.28, 0.1, 0.35, 0.2] |
| FULL+QVL-LoRA (4k best) | [0, 1, 2, 3] | 0.898±0.002 | 0.900±0.008 | 0.865±0.005 | 0.882±0.002 | 0.960±0.001 | 0.901 | 0.886 | 0.638 | [0.25, 0.24, 0.02, 0.2, 0.27] |
| FULL+QVL, fusion -> cross-attention | [0, 1, 2, 3] | 0.896±0.003 | 0.900±0.010 | 0.862±0.009 | 0.880±0.003 | 0.959±0.001 | 0.900 | 0.884 | 0.641 | [0.13, 0.27, 0.03, 0.21, 0.29] |
| FULL+QVL, fusion -> bilinear | [0, 1, 2, 3] | 0.896±0.004 | 0.900±0.014 | 0.861±0.007 | 0.880±0.003 | 0.960±0.002 | 0.899 | 0.883 | 0.654 | [0.34, 0.31, 0.01, 0.17, 0.29] |
| FULL+QVL + cross-attn + bilinear | [0, 1, 2, 3] | 0.895±0.003 | 0.897±0.010 | 0.861±0.009 | 0.879±0.003 | 0.959±0.002 | 0.900 | 0.884 | 0.636 | [0.18, 0.25, 0.0, 0.19, 0.26, 0.02, 0.16] |

Paired bootstrap vs the matching baseline stack (same seeds only):
- FULL, fusion -> cross-attention vs FULL (seeds [0, 1, 2, 3]): acc -0.0007 (p=0.652) P +0.0019 (p=0.255) R -0.0043 (p=0.892) F1 -0.0013 (p=0.700) AUC -0.0005 (p=0.882) | McNemar p=0.822
- FULL, fusion -> bilinear vs FULL (seeds [0, 1, 2, 3]): acc +0.0006 (p=0.428) P +0.0053 (p=0.122) R -0.0049 (p=0.853) F1 -0.0000 (p=0.503) AUC +0.0012 (p=0.120) | McNemar p=0.876
- FULL + cross-attention head vs FULL (seeds [0, 1, 2, 3]): acc +0.0019 (p=0.098) P +0.0022 (p=0.158) R +0.0021 (p=0.198) F1 +0.0022 (p=0.091) AUC -0.0002 (p=0.798) | McNemar p=0.243
- FULL + bilinear head vs FULL (seeds [0, 1, 2, 3]): acc +0.0026 (p=0.099) P +0.0037 (p=0.098) R +0.0021 (p=0.267) F1 +0.0029 (p=0.103) AUC +0.0010 (p=0.004) | McNemar p=0.2
- FULL+QVL, fusion -> cross-attention vs FULL+QVL-LoRA (4k best) (seeds [0, 1, 2, 3]): acc -0.0014 (p=0.848) P -0.0003 (p=0.548) R -0.0031 (p=0.932) F1 -0.0018 (p=0.857) AUC -0.0000 (p=0.502) | McNemar p=0.405
- FULL+QVL, fusion -> bilinear vs FULL+QVL-LoRA (4k best) (seeds [0, 1, 2, 3]): acc -0.0024 (p=0.866) P -0.0028 (p=0.793) R -0.0027 (p=0.799) F1 -0.0028 (p=0.856) AUC +0.0008 (p=0.120) | McNemar p=0.337
- FULL+QVL + cross-attn + bilinear vs FULL+QVL-LoRA (4k best) (seeds [0, 1, 2, 3]): acc -0.0014 (p=0.876) P -0.0016 (p=0.792) R -0.0017 (p=0.830) F1 -0.0017 (p=0.864) AUC +0.0003 (p=0.188) | McNemar p=0.377