## G. Disagreement-aware late fusion

### G1. Current best 4k stack (FULL) + disagreement
Base models: fusion_all_mlp, clipL_lora, deberta, Q3 | seeds [0, 1] | disagreement features: std, range, pairgap, entropy, vote_split, qwen_vs_rest, clipL_vs_deberta
| stacker | acc | P | R | F1 | AUC | ens acc | ens F1 | Snopes AUC | Snopes acc |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 0.886±0.002 | 0.889±0.007 | 0.847±0.003 | 0.867±0.002 | 0.953±0.001 | 0.890 | 0.873 | 0.637 | 0.530 |
| DA-feat | 0.884±0.001 | 0.886±0.018 | 0.848±0.019 | 0.866±0.002 | 0.952±0.002 | 0.889 | 0.872 | 0.627 | 0.545 |
| DA-int | 0.880±0.001 | 0.879±0.013 | 0.846±0.018 | 0.862±0.003 | 0.947±0.000 | 0.885 | 0.867 | 0.617 | 0.540 |
| DA-gate | 0.885±0.001 | 0.886±0.007 | 0.848±0.006 | 0.867±0.000 | 0.952±0.002 | 0.889 | 0.872 | 0.634 | 0.541 |
- DA-feat vs FULL (paired bootstrap on seed ensembles): acc -0.0012 (p=0.774) P -0.0025 (p=0.826) R -0.0001 (p=0.549) F1 -0.0013 (p=0.729) AUC -0.0006 (p=0.974) | McNemar p=0.597
- DA-int vs FULL (paired bootstrap on seed ensembles): acc -0.0053 (p=0.982) P -0.0062 (p=0.946) R -0.0060 (p=0.928) F1 -0.0061 (p=0.979) AUC -0.0032 (p=1.000) | McNemar p=0.0651
- DA-gate vs FULL (paired bootstrap on seed ensembles): acc -0.0012 (p=0.790) P -0.0017 (p=0.752) R -0.0011 (p=0.713) F1 -0.0014 (p=0.769) AUC -0.0005 (p=0.922) | McNemar p=0.56

Accuracy by disagreement tercile (std of base probabilities, Fakeddit test, seed ensembles):
| tercile | n | fake share | FULL | DA-feat | DA-int | DA-gate |
|---|---|---|---|---|---|---|
| low | 1403 | 0.67 | 0.953 | 0.954 | 0.954 | 0.954 |
| mid | 1403 | 0.35 | 0.880 | 0.883 | 0.883 | 0.881 |
| high | 1404 | 0.30 | 0.838 | 0.830 | 0.818 | 0.833 |
Mean DA-gate weight per base model, low vs high disagreement: fusion_all_mlp 0.81->1.26, clipL_lora 1.61->0.66, deberta 0.72->1.01, Q3 0.86->1.06

### G2. FULL with image-only and text-only branch heads (gives the image-vs-text gap)
Base models: fusion_all_mlp, clipL_lora, deberta, Q3, ext_imgonly, ext_textonly | seeds [0, 1] | disagreement features: std, range, pairgap, entropy, vote_split, qwen_vs_rest, img_vs_text, clipL_vs_deberta
| stacker | acc | P | R | F1 | AUC | ens acc | ens F1 | Snopes AUC | Snopes acc |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 0.887±0.000 | 0.890±0.003 | 0.849±0.005 | 0.869±0.001 | 0.954±0.000 | 0.888 | 0.871 | 0.636 | 0.570 |
| DA-feat | 0.885±0.001 | 0.884±0.013 | 0.851±0.015 | 0.867±0.002 | 0.951±0.002 | 0.888 | 0.872 | 0.640 | 0.561 |
| DA-int | 0.872±0.001 | 0.871±0.015 | 0.834±0.016 | 0.852±0.001 | 0.943±0.002 | 0.888 | 0.870 | 0.632 | 0.547 |
| DA-gate | 0.883±0.005 | 0.879±0.010 | 0.851±0.000 | 0.865±0.005 | 0.951±0.003 | 0.892 | 0.875 | 0.633 | 0.578 |
- DA-feat vs FULL (paired bootstrap on seed ensembles): acc +0.0003 (p=0.467) P -0.0038 (p=0.903) R +0.0054 (p=0.080) F1 +0.0010 (p=0.344) AUC -0.0013 (p=0.998) | McNemar p=1
- DA-int vs FULL (paired bootstrap on seed ensembles): acc -0.0004 (p=0.576) P -0.0031 (p=0.750) R +0.0027 (p=0.304) F1 -0.0001 (p=0.517) AUC -0.0048 (p=1.000) | McNemar p=0.937
- DA-gate vs FULL (paired bootstrap on seed ensembles): acc +0.0035 (p=0.070) P +0.0009 (p=0.402) R +0.0080 (p=0.021) F1 +0.0046 (p=0.044) AUC -0.0003 (p=0.690) | McNemar p=0.155

Accuracy by disagreement tercile (std of base probabilities, Fakeddit test, seed ensembles):
| tercile | n | fake share | FULL | DA-feat | DA-int | DA-gate |
|---|---|---|---|---|---|---|
| low | 1403 | 0.56 | 0.967 | 0.967 | 0.968 | 0.968 |
| mid | 1403 | 0.40 | 0.872 | 0.876 | 0.875 | 0.881 |
| high | 1404 | 0.36 | 0.825 | 0.822 | 0.821 | 0.826 |
Mean DA-gate weight per base model, low vs high disagreement: fusion_all_mlp 0.63->1.29, clipL_lora 1.63->0.73, deberta 0.93->0.87, Q3 0.93->1.23, ext_imgonly 0.99->0.86, ext_textonly 0.89->1.02

### G3. FULL+EXT (fusion -> ext_cons, + DeBERTa caption+OCR) + disagreement
Base models: ext_cons, clipL_lora, deberta, Q3, debcapocr | seeds [0, 1] | disagreement features: std, range, pairgap, entropy, vote_split, qwen_vs_rest, clipL_vs_deberta
| stacker | acc | P | R | F1 | AUC | ens acc | ens F1 | Snopes AUC | Snopes acc |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 0.888±0.004 | 0.893±0.009 | 0.848±0.000 | 0.870±0.004 | 0.955±0.003 | 0.892 | 0.874 | 0.644 | 0.534 |
| DA-feat | 0.887±0.005 | 0.888±0.019 | 0.853±0.011 | 0.870±0.004 | 0.954±0.003 | 0.893 | 0.876 | 0.638 | 0.542 |
| DA-int | 0.879±0.006 | 0.880±0.017 | 0.842±0.006 | 0.860±0.005 | 0.948±0.001 | 0.886 | 0.868 | 0.625 | 0.523 |
| DA-gate | 0.888±0.004 | 0.888±0.012 | 0.854±0.004 | 0.871±0.004 | 0.954±0.003 | 0.892 | 0.875 | 0.638 | 0.535 |
- DA-feat vs FULL (paired bootstrap on seed ensembles): acc +0.0007 (p=0.339) P -0.0016 (p=0.816) R +0.0037 (p=0.058) F1 +0.0012 (p=0.231) AUC -0.0000 (p=0.584) | McNemar p=0.711
- DA-int vs FULL (paired bootstrap on seed ensembles): acc -0.0059 (p=0.992) P -0.0081 (p=0.991) R -0.0055 (p=0.907) F1 -0.0067 (p=0.985) AUC -0.0039 (p=1.000) | McNemar p=0.0274
- DA-gate vs FULL (paired bootstrap on seed ensembles): acc +0.0002 (p=0.478) P -0.0022 (p=0.905) R +0.0031 (p=0.097) F1 +0.0006 (p=0.344) AUC -0.0006 (p=0.974) | McNemar p=1

Accuracy by disagreement tercile (std of base probabilities, Fakeddit test, seed ensembles):
| tercile | n | fake share | FULL | DA-feat | DA-int | DA-gate |
|---|---|---|---|---|---|---|
| low | 1403 | 0.65 | 0.967 | 0.967 | 0.966 | 0.967 |
| mid | 1403 | 0.33 | 0.900 | 0.902 | 0.896 | 0.900 |
| high | 1404 | 0.34 | 0.809 | 0.809 | 0.796 | 0.810 |
Mean DA-gate weight per base model, low vs high disagreement: ext_cons 1.14->1.00, clipL_lora 1.54->0.94, deberta 0.81->1.03, Q3 0.78->1.43, debcapocr 0.73->0.60

### G4. MediaEval: Late BEST (MediaEval-scored re-runs) + disagreement
Base models: fusionme_all_mlp, clipLme_lora, Q3 | seeds [0, 1] | disagreement features: std, range, pairgap, entropy, vote_split, qwen_vs_rest
| stacker | acc | P | R | F1 | AUC | ens acc | ens F1 | ME AUC | ME acc |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 0.882±0.002 | 0.885±0.007 | 0.842±0.004 | 0.863±0.001 | 0.951±0.001 | 0.885 | 0.867 | 0.710 | 0.535 |
| DA-feat | 0.882±0.001 | 0.891±0.013 | 0.836±0.017 | 0.862±0.003 | 0.951±0.001 | 0.885 | 0.866 | 0.688 | 0.526 |
| DA-int | 0.878±0.001 | 0.897±0.004 | 0.818±0.003 | 0.856±0.000 | 0.948±0.000 | 0.882 | 0.861 | 0.678 | 0.514 |
| DA-gate | 0.882±0.002 | 0.889±0.003 | 0.839±0.008 | 0.863±0.003 | 0.950±0.002 | 0.886 | 0.867 | 0.713 | 0.535 |
- DA-feat vs FULL (paired bootstrap on seed ensembles): acc +0.0000 (p=0.525) P +0.0064 (p=0.003) R -0.0075 (p=1.000) F1 -0.0010 (p=0.712) AUC -0.0002 (p=0.780) | McNemar p=1
- DA-int vs FULL (paired bootstrap on seed ensembles): acc -0.0031 (p=0.936) P +0.0088 (p=0.002) R -0.0183 (p=1.000) F1 -0.0057 (p=0.991) AUC -0.0024 (p=1.000) | McNemar p=0.177
- DA-gate vs FULL (paired bootstrap on seed ensembles): acc +0.0002 (p=0.470) P +0.0001 (p=0.488) R +0.0005 (p=0.448) F1 +0.0003 (p=0.424) AUC -0.0007 (p=0.984) | McNemar p=1

Accuracy by disagreement tercile (std of base probabilities, Fakeddit test, seed ensembles):
| tercile | n | fake share | FULL | DA-feat | DA-int | DA-gate |
|---|---|---|---|---|---|---|
| low | 1403 | 0.70 | 0.934 | 0.932 | 0.934 | 0.934 |
| mid | 1403 | 0.39 | 0.877 | 0.880 | 0.876 | 0.875 |
| high | 1404 | 0.24 | 0.845 | 0.844 | 0.837 | 0.848 |
Mean DA-gate weight per base model, low vs high disagreement: fusionme_all_mlp 0.85->1.23, clipLme_lora 1.28->0.71, Q3 0.87->1.07