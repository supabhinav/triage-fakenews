# TRIAGE: trust-aware routing between pattern and knowledge experts

Pattern-expert base models (seeds available): fusionme_all_mlp [0, 1, 2, 3, 4], siglipme_lora [0], clipLme_lora [0, 1], b32me_lora [0, 1, 2, 3, 4], Q3 [0, 1, 2, 3, 4], ext_imgonly [0, 1, 2, 3, 4], ext_textonly [0, 1, 2, 3, 4]
- knowledge expert Fakeddit: no-evidence = ['qwen7b', 'llm14b', 'llm32b'] | evidence = ['qwen7b', 'llm14b+ev:all_clean(9%)', 'llm32b']
- knowledge expert Snopes: no-evidence = ['qwen7b', 'llm14b', 'llm32b'] | evidence = ['qwen7b+ev:all_clean(99%)', 'llm14b+ev:all_clean(99%)', 'llm32b+ev:all_clean(99%)']
- knowledge expert MediaEval: no-evidence = ['qwen7b', 'llm14b', 'llm32b'] | evidence = ['qwen7b+ev:all_clean(48%)', 'llm14b+ev:all_clean(48%)', 'llm32b']
- SML reliability estimates v=2*balacc-1 [pattern, knowledge, Qwen-3B] (unlabelled): Fakeddit [0.566, 0.533, 0.556], Snopes [0.081, 0.599, 0.658], MediaEval [0.343, 0.516, 0.702]

## LODO-shift (held-out shifted domain never seen; Fakeddit via 5-fold cross-fitting)


### Fakeddit (n=4210, fake share 0.442; majority acc 0.558)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.875±0.005 | 0.845±0.009 | 0.879±0.015 | 0.861±0.006 | 0.874±0.005 | 0.944±0.004 | 0.052±0.004 | 0.95 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.867±0.005 | 0.832±0.009 | 0.876±0.011 | 0.853±0.005 | 0.866±0.005 | 0.940±0.004 | 0.185±0.007 | 0.52 |
| TRIAGE + 20 labelled target posts | 0.875±0.005 | 0.845±0.009 | 0.879±0.015 | 0.861±0.006 | 0.874±0.005 | 0.944±0.004 | 0.052±0.004 | 0.95 |
| TRIAGE + 50 labelled target posts | 0.875±0.005 | 0.845±0.009 | 0.879±0.015 | 0.861±0.006 | 0.874±0.005 | 0.944±0.004 | 0.052±0.004 | 0.95 |
| TRIAGE-logit (gate weights experts in logit space) | 0.876±0.004 | 0.845±0.006 | 0.880±0.010 | 0.862±0.005 | 0.874±0.004 | 0.944±0.004 | 0.040±0.005 | 0.65 |
| - SML reliability feature | 0.872±0.005 | 0.840±0.010 | 0.877±0.013 | 0.858±0.005 | 0.871±0.005 | 0.944±0.004 | 0.055±0.004 | 0.92 |
| - disagreement signals (pattern + knowledge) | 0.873±0.008 | 0.841±0.009 | 0.879±0.012 | 0.859±0.008 | 0.872±0.008 | 0.945±0.005 | 0.049±0.005 | 0.95 |
| - OOD scores | 0.875±0.005 | 0.845±0.009 | 0.879±0.014 | 0.862±0.006 | 0.874±0.005 | 0.944±0.004 | 0.051±0.005 | 0.96 |
| + prior-shift correction (Saerens EM) | 0.877±0.003 | 0.857±0.011 | 0.868±0.017 | 0.862±0.005 | 0.876±0.003 | 0.944±0.003 | 0.043±0.005 | 0.95 |
| - soft gate (hard routing) | 0.876±0.004 | 0.848±0.008 | 0.877±0.014 | 0.862±0.005 | 0.875±0.004 | 0.944±0.004 | 0.044±0.003 | 1.00 |
| calibration on Fakeddit only (instead of pooled sources) | 0.878±0.007 | 0.879±0.010 | 0.839±0.015 | 0.858±0.008 | 0.875±0.007 | 0.944±0.003 | 0.026±0.003 | 0.94 |
| - evidence (no-retrieval LLM) | 0.875±0.005 | 0.845±0.009 | 0.878±0.014 | 0.861±0.005 | 0.874±0.005 | 0.944±0.004 | 0.052±0.004 | 0.95 |
| Static stacking of the two experts | 0.873±0.005 | 0.841±0.010 | 0.879±0.014 | 0.860±0.006 | 0.872±0.005 | 0.944±0.004 | 0.046±0.003 | - |
| Plain average of the two experts | 0.866±0.005 | 0.831±0.009 | 0.876±0.011 | 0.853±0.006 | 0.865±0.005 | 0.939±0.004 | 0.190±0.005 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.876±0.004 | 0.848±0.008 | 0.877±0.014 | 0.862±0.005 | 0.875±0.004 | 0.944±0.004 | 0.044±0.003 | 1.00 |
| Previous best system, raw (no recalibration) | 0.877±0.006 | 0.882±0.010 | 0.834±0.018 | 0.857±0.008 | 0.874±0.006 | 0.945±0.005 | 0.028±0.008 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.560±0.000 | 0.501±0.000 | 0.801±0.000 | 0.617±0.000 | 0.550±0.000 | 0.665±0.000 | 0.077±0.001 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.562±0.000 | 0.503±0.000 | 0.809±0.001 | 0.620±0.000 | 0.551±0.000 | 0.662±0.000 | 0.076±0.002 | 0.00 |

### Snopes (n=412, fake share 0.709; majority acc 0.709)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.719±0.074 | 0.815±0.056 | 0.782±0.051 | 0.798±0.053 | 0.669±0.088 | 0.704±0.117 | 0.196±0.042 | 0.60 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.805±0.007 | 0.862±0.012 | 0.864±0.027 | 0.863±0.008 | 0.764±0.002 | 0.832±0.005 | 0.230±0.008 | 0.09 |
| TRIAGE + 20 labelled target posts | 0.718±0.073 | 0.814±0.056 | 0.780±0.049 | 0.797±0.052 | 0.668±0.087 | 0.704±0.117 | 0.194±0.041 | 0.60 |
| TRIAGE + 50 labelled target posts | 0.721±0.070 | 0.815±0.055 | 0.786±0.048 | 0.800±0.050 | 0.669±0.085 | 0.703±0.119 | 0.192±0.037 | 0.58 |
| TRIAGE-logit (gate weights experts in logit space) | 0.718±0.072 | 0.815±0.056 | 0.780±0.047 | 0.797±0.051 | 0.668±0.087 | 0.697±0.123 | 0.236±0.093 | 0.60 |
| - SML reliability feature | 0.694±0.012 | 0.784±0.008 | 0.786±0.031 | 0.784±0.013 | 0.628±0.008 | 0.631±0.006 | 0.158±0.014 | 0.73 |
| - disagreement signals (pattern + knowledge) | 0.718±0.069 | 0.808±0.048 | 0.790±0.060 | 0.799±0.051 | 0.664±0.080 | 0.696±0.109 | 0.181±0.037 | 0.62 |
| - OOD scores | 0.714±0.068 | 0.804±0.046 | 0.789±0.062 | 0.796±0.051 | 0.658±0.077 | 0.688±0.099 | 0.183±0.030 | 0.63 |
| + prior-shift correction (Saerens EM) | 0.543±0.230 | 0.434±0.396 | 0.577±0.527 | 0.495±0.452 | 0.385±0.153 | 0.704±0.117 | 0.348±0.289 | 0.60 |
| - soft gate (hard routing) | 0.717±0.071 | 0.815±0.056 | 0.777±0.045 | 0.796±0.050 | 0.666±0.085 | 0.699±0.110 | 0.194±0.039 | 0.60 |
| calibration on Fakeddit only (instead of pooled sources) | 0.619±0.071 | 0.813±0.054 | 0.599±0.073 | 0.689±0.065 | 0.598±0.069 | 0.673±0.088 | 0.287±0.032 | 0.63 |
| - evidence (no-retrieval LLM) | 0.690±0.035 | 0.760±0.018 | 0.827±0.113 | 0.788±0.040 | 0.586±0.025 | 0.689±0.096 | 0.177±0.018 | 0.60 |
| Static stacking of the two experts | 0.611±0.024 | 0.728±0.018 | 0.722±0.023 | 0.725±0.018 | 0.531±0.030 | 0.525±0.027 | 0.190±0.009 | - |
| Plain average of the two experts | 0.710±0.013 | 0.789±0.008 | 0.807±0.034 | 0.798±0.014 | 0.643±0.008 | 0.698±0.008 | 0.150±0.013 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.665±0.008 | 0.771±0.005 | 0.750±0.023 | 0.760±0.010 | 0.602±0.004 | 0.616±0.007 | 0.163±0.015 | 1.00 |
| Previous best system, raw (no recalibration) | 0.556±0.037 | 0.766±0.008 | 0.538±0.077 | 0.629±0.054 | 0.534±0.025 | 0.617±0.017 | 0.281±0.032 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.794±0.000 | 0.876±0.000 | 0.825±0.000 | 0.850±0.000 | 0.760±0.000 | 0.820±0.000 | 0.236±0.000 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.731±0.000 | 0.741±0.000 | 0.952±0.000 | 0.834±0.000 | 0.563±0.000 | 0.795±0.000 | 0.192±0.000 | 0.00 |

### MediaEval (n=627, fake share 0.651; majority acc 0.651)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.656±0.039 | 0.739±0.021 | 0.730±0.077 | 0.733±0.042 | 0.623±0.034 | 0.688±0.027 | 0.120±0.032 | 0.98 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.630±0.008 | 0.722±0.017 | 0.705±0.044 | 0.712±0.016 | 0.596±0.012 | 0.663±0.006 | 0.099±0.016 | 0.49 |
| TRIAGE + 20 labelled target posts | 0.656±0.039 | 0.739±0.021 | 0.730±0.077 | 0.732±0.042 | 0.622±0.034 | 0.688±0.027 | 0.120±0.032 | 0.98 |
| TRIAGE + 50 labelled target posts | 0.657±0.039 | 0.739±0.022 | 0.732±0.077 | 0.734±0.042 | 0.623±0.035 | 0.688±0.027 | 0.120±0.033 | 0.98 |
| TRIAGE-logit (gate weights experts in logit space) | 0.654±0.039 | 0.741±0.020 | 0.722±0.073 | 0.729±0.041 | 0.623±0.034 | 0.679±0.036 | 0.155±0.051 | 0.92 |
| - SML reliability feature | 0.662±0.036 | 0.744±0.022 | 0.732±0.072 | 0.737±0.038 | 0.629±0.033 | 0.695±0.025 | 0.118±0.035 | 0.93 |
| - disagreement signals (pattern + knowledge) | 0.672±0.048 | 0.757±0.028 | 0.730±0.063 | 0.743±0.043 | 0.645±0.048 | 0.700±0.042 | 0.124±0.017 | 0.97 |
| - OOD scores | 0.654±0.043 | 0.736±0.019 | 0.731±0.083 | 0.732±0.046 | 0.620±0.036 | 0.686±0.026 | 0.119±0.033 | 0.96 |
| + prior-shift correction (Saerens EM) | 0.633±0.085 | 0.709±0.039 | 0.772±0.296 | 0.708±0.137 | 0.532±0.046 | 0.688±0.027 | 0.152±0.048 | 0.98 |
| - soft gate (hard routing) | 0.654±0.037 | 0.740±0.022 | 0.723±0.075 | 0.730±0.041 | 0.622±0.034 | 0.686±0.027 | 0.121±0.031 | 1.00 |
| calibration on Fakeddit only (instead of pooled sources) | 0.553±0.033 | 0.765±0.024 | 0.453±0.055 | 0.568±0.046 | 0.552±0.032 | 0.687±0.027 | 0.228±0.035 | 0.96 |
| - evidence (no-retrieval LLM) | 0.655±0.040 | 0.739±0.021 | 0.725±0.079 | 0.730±0.044 | 0.622±0.035 | 0.686±0.027 | 0.119±0.033 | 0.97 |
| Static stacking of the two experts | 0.613±0.019 | 0.740±0.019 | 0.627±0.045 | 0.678±0.024 | 0.596±0.018 | 0.670±0.023 | 0.141±0.026 | - |
| Plain average of the two experts | 0.630±0.017 | 0.722±0.018 | 0.703±0.050 | 0.712±0.022 | 0.596±0.018 | 0.670±0.024 | 0.107±0.016 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.654±0.036 | 0.740±0.021 | 0.723±0.074 | 0.729±0.040 | 0.621±0.032 | 0.685±0.026 | 0.120±0.031 | 1.00 |
| Previous best system, raw (no recalibration) | 0.547±0.041 | 0.770±0.030 | 0.432±0.066 | 0.552±0.057 | 0.546±0.040 | 0.697±0.041 | 0.271±0.034 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.563±0.000 | 0.661±0.000 | 0.674±0.000 | 0.667±0.000 | 0.515±0.000 | 0.592±0.000 | 0.156±0.000 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.525±0.000 | 0.646±0.000 | 0.596±0.000 | 0.620±0.000 | 0.493±0.000 | 0.548±0.000 | 0.183±0.000 | 0.00 |

### Domain-average (unweighted mean over the 3 domains, seed-mean)

| system | avg acc | avg macro-F1 | avg F1 | avg AUC | worst-domain AUC | pooled AUC |
|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.750 | 0.722 | 0.797 | 0.779 | 0.688 | 0.917 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.768 | 0.742 | 0.809 | 0.812 | 0.663 | 0.913 |
| TRIAGE + 20 labelled target posts | 0.750 | 0.721 | 0.797 | 0.779 | 0.688 | 0.917 |
| TRIAGE + 50 labelled target posts | 0.751 | 0.722 | 0.798 | 0.778 | 0.688 | 0.917 |
| TRIAGE-logit (gate weights experts in logit space) | 0.749 | 0.722 | 0.796 | 0.773 | 0.679 | 0.902 |
| - SML reliability feature | 0.742 | 0.709 | 0.793 | 0.757 | 0.631 | 0.916 |
| - disagreement signals (pattern + knowledge) | 0.755 | 0.727 | 0.800 | 0.780 | 0.696 | 0.918 |
| - OOD scores | 0.748 | 0.717 | 0.796 | 0.773 | 0.686 | 0.917 |
| + prior-shift correction (Saerens EM) | 0.684 | 0.598 | 0.689 | 0.779 | 0.688 | 0.887 |
| - soft gate (hard routing) | 0.749 | 0.721 | 0.796 | 0.777 | 0.686 | 0.917 |
| calibration on Fakeddit only (instead of pooled sources) | 0.683 | 0.675 | 0.705 | 0.768 | 0.673 | 0.911 |
| - evidence (no-retrieval LLM) | 0.740 | 0.694 | 0.793 | 0.773 | 0.686 | 0.916 |
| Static stacking of the two experts | 0.699 | 0.667 | 0.754 | 0.713 | 0.525 | 0.908 |
| Plain average of the two experts | 0.736 | 0.701 | 0.787 | 0.769 | 0.670 | 0.911 |
| Pattern expert only (DA-gated, calibrated) | 0.732 | 0.699 | 0.784 | 0.749 | 0.616 | 0.915 |
| Previous best system, raw (no recalibration) | 0.660 | 0.652 | 0.679 | 0.753 | 0.617 | 0.911 |
| Knowledge expert only (evidence LLM, calibrated) | 0.639 | 0.608 | 0.711 | 0.693 | 0.592 | 0.668 |
| Knowledge expert only (no evidence, calibrated) | 0.606 | 0.536 | 0.691 | 0.668 | 0.548 | 0.655 |

### Paired bootstrap, TRIAGE (full) minus system (seed ensembles; 2000 resamples, AUC 500; one-sided p = share of resamples <= 0)

| domain | vs system | d acc (p) | d macro-F1 (p) | d F1 (p) | d AUC (p) |
|---|---|---|---|---|---|
| Fakeddit (post) | TRIAGE-U: unsupervised reliability gate only (no router training) | +0.004 (0.044) | +0.004 (0.045) | +0.003 (0.097) | +0.005 (0.000) |
| Fakeddit (post) | TRIAGE + 20 labelled target posts | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) |
| Fakeddit (post) | TRIAGE + 50 labelled target posts | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) |
| Fakeddit (post) | TRIAGE-logit (gate weights experts in logit space) | -0.001 (0.877) | -0.001 (0.876) | -0.001 (0.889) | +0.001 (0.056) |
| Fakeddit (post) | - SML reliability feature | +0.002 (0.028) | +0.002 (0.025) | +0.003 (0.028) | +0.000 (0.010) |
| Fakeddit (post) | - disagreement signals (pattern + knowledge) | +0.000 (0.416) | +0.000 (0.415) | +0.000 (0.475) | +0.000 (0.256) |
| Fakeddit (post) | - OOD scores | -0.000 (0.573) | +0.000 (0.447) | +0.000 (0.439) | +0.000 (0.352) |
| Fakeddit (post) | + prior-shift correction (Saerens EM) | +0.001 (0.357) | +0.001 (0.279) | +0.002 (0.095) | +0.000 (0.002) |
| Fakeddit (post) | - soft gate (hard routing) | +0.000 (0.463) | +0.000 (0.386) | +0.001 (0.336) | +0.000 (0.358) |
| Fakeddit (post) | calibration on Fakeddit only (instead of pooled sources) | -0.005 (0.947) | -0.004 (0.888) | +0.000 (0.473) | +0.000 (0.142) |
| Fakeddit (post) | - evidence (no-retrieval LLM) | +0.000 (0.411) | +0.000 (0.411) | +0.000 (0.411) | +0.000 (0.134) |
| Fakeddit (post) | Static stacking of the two experts | +0.000 (0.372) | +0.000 (0.372) | +0.000 (0.417) | +0.000 (0.004) |
| Fakeddit (post) | Plain average of the two experts | +0.005 (0.011) | +0.005 (0.013) | +0.005 (0.027) | +0.006 (0.000) |
| Fakeddit (post) | Pattern expert only (DA-gated, calibrated) | +0.000 (0.463) | +0.000 (0.386) | +0.001 (0.336) | +0.000 (0.358) |
| Fakeddit (post) | Previous best system, raw (no recalibration) | -0.003 (0.853) | -0.002 (0.734) | +0.003 (0.215) | +0.000 (0.130) |
| Fakeddit (post) | Knowledge expert only (evidence LLM, calibrated) | +0.321 (0.000) | +0.330 (0.000) | +0.251 (0.000) | +0.283 (0.000) |
| Fakeddit (post) | Knowledge expert only (no evidence, calibrated) | +0.319 (0.000) | +0.328 (0.000) | +0.247 (0.000) | +0.287 (0.000) |
| Snopes (post) | TRIAGE-U: unsupervised reliability gate only (no router training) | -0.119 (1.000) | -0.142 (1.000) | -0.085 (1.000) | -0.161 (1.000) |
| Snopes (post) | TRIAGE + 20 labelled target posts | -0.005 (1.000) | -0.004 (1.000) | -0.004 (1.000) | -0.002 (1.000) |
| Snopes (post) | TRIAGE + 50 labelled target posts | -0.007 (0.951) | -0.005 (0.807) | -0.007 (0.961) | -0.002 (0.740) |
| Snopes (post) | TRIAGE-logit (gate weights experts in logit space) | -0.020 (0.983) | -0.019 (0.967) | -0.016 (0.982) | -0.105 (1.000) |
| Snopes (post) | - SML reliability feature | +0.002 (0.454) | +0.007 (0.275) | -0.000 (0.510) | +0.041 (0.000) |
| Snopes (post) | - disagreement signals (pattern + knowledge) | -0.010 (0.909) | -0.007 (0.779) | -0.009 (0.924) | +0.009 (0.002) |
| Snopes (post) | - OOD scores | -0.003 (0.827) | -0.001 (0.614) | -0.003 (0.841) | +0.013 (0.000) |
| Snopes (post) | + prior-shift correction (Saerens EM) | +0.029 (0.000) | +0.024 (0.002) | +0.026 (0.000) | +0.035 (0.000) |
| Snopes (post) | - soft gate (hard routing) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | -0.003 (0.992) |
| Snopes (post) | calibration on Fakeddit only (instead of pooled sources) | +0.133 (0.000) | +0.086 (0.000) | +0.158 (0.000) | -0.010 (0.934) |
| Snopes (post) | - evidence (no-retrieval LLM) | +0.012 (0.118) | +0.019 (0.029) | +0.007 (0.185) | +0.037 (0.000) |
| Snopes (post) | Static stacking of the two experts | +0.076 (0.000) | +0.101 (0.000) | +0.050 (0.001) | +0.150 (0.000) |
| Snopes (post) | Plain average of the two experts | -0.029 (0.995) | -0.025 (0.979) | -0.025 (0.997) | -0.027 (1.000) |
| Snopes (post) | Pattern expert only (DA-gated, calibrated) | +0.024 (0.014) | +0.029 (0.006) | +0.017 (0.021) | +0.056 (0.000) |
| Snopes (post) | Previous best system, raw (no recalibration) | +0.128 (0.000) | +0.089 (0.000) | +0.140 (0.000) | +0.058 (0.000) |
| Snopes (post) | Knowledge expert only (evidence LLM, calibrated) | -0.098 (1.000) | -0.123 (1.000) | -0.066 (1.000) | -0.143 (1.000) |
| Snopes (post) | Knowledge expert only (no evidence, calibrated) | -0.034 (0.898) | +0.073 (0.021) | -0.050 (0.997) | -0.118 (1.000) |
| MediaEval (event-cluster) | TRIAGE-U: unsupervised reliability gate only (no router training) | +0.011 (0.332) | +0.011 (0.309) | +0.010 (0.359) | +0.014 (0.436) |
| MediaEval (event-cluster) | TRIAGE + 20 labelled target posts | -0.002 (0.807) | -0.001 (0.634) | -0.002 (0.841) | -0.000 (0.724) |
| MediaEval (event-cluster) | TRIAGE + 50 labelled target posts | -0.005 (0.913) | -0.003 (0.836) | -0.005 (0.935) | -0.000 (0.498) |
| MediaEval (event-cluster) | TRIAGE-logit (gate weights experts in logit space) | +0.002 (0.430) | +0.001 (0.489) | +0.003 (0.222) | +0.015 (0.088) |
| MediaEval (event-cluster) | - SML reliability feature | -0.004 (0.685) | -0.008 (0.718) | -0.001 (0.552) | -0.010 (0.834) |
| MediaEval (event-cluster) | - disagreement signals (pattern + knowledge) | -0.017 (0.910) | -0.019 (0.947) | -0.014 (0.869) | -0.011 (0.926) |
| MediaEval (event-cluster) | - OOD scores | -0.007 (0.931) | -0.005 (0.865) | -0.007 (0.946) | +0.001 (0.386) |
| MediaEval (event-cluster) | + prior-shift correction (Saerens EM) | -0.085 (0.898) | -0.036 (0.750) | -0.091 (0.953) | +0.003 (0.030) |
| MediaEval (event-cluster) | - soft gate (hard routing) | +0.004 (0.226) | +0.003 (0.226) | +0.004 (0.226) | +0.001 (0.366) |
| MediaEval (event-cluster) | calibration on Fakeddit only (instead of pooled sources) | +0.083 (0.122) | +0.047 (0.196) | +0.148 (0.014) | +0.001 (0.186) |
| MediaEval (event-cluster) | - evidence (no-retrieval LLM) | +0.002 (0.412) | +0.002 (0.300) | +0.001 (0.428) | +0.001 (0.148) |
| MediaEval (event-cluster) | Static stacking of the two experts | +0.020 (0.276) | +0.003 (0.433) | +0.035 (0.169) | +0.010 (0.454) |
| MediaEval (event-cluster) | Plain average of the two experts | +0.005 (0.389) | +0.006 (0.362) | +0.004 (0.417) | +0.009 (0.462) |
| MediaEval (event-cluster) | Pattern expert only (DA-gated, calibrated) | +0.005 (0.123) | +0.005 (0.096) | +0.004 (0.130) | +0.003 (0.180) |
| MediaEval (event-cluster) | Previous best system, raw (no recalibration) | +0.096 (0.103) | +0.060 (0.152) | +0.170 (0.011) | -0.009 (0.884) |
| MediaEval (event-cluster) | Knowledge expert only (evidence LLM, calibrated) | +0.066 (0.210) | +0.076 (0.186) | +0.046 (0.248) | +0.070 (0.260) |
| MediaEval (event-cluster) | Knowledge expert only (no evidence, calibrated) | +0.102 (0.132) | +0.092 (0.170) | +0.091 (0.117) | +0.109 (0.212) |

Router coefficients (standardised; positive = trust the pattern expert more), mean over seeds x folds: maha_joint +0.34, knn_joint -0.15, knn_img -0.06, knn_txt +0.24, conf_pat +0.84, conf_know -0.17, gap -0.29, dis_pat -0.20, dis_know +0.38, rel +0.79, loglen -0.18

## LODO-strict (target domain never seen by the router)


### Fakeddit (n=4210, fake share 0.442; majority acc 0.558)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.607±0.062 | 0.532±0.042 | 0.987±0.006 | 0.691±0.035 | 0.574±0.081 | 0.857±0.045 | 0.254±0.022 | 0.38 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.538±0.030 | 0.490±0.016 | 0.997±0.001 | 0.657±0.014 | 0.475±0.049 | 0.923±0.009 | 0.297±0.009 | 0.52 |
| TRIAGE + 20 labelled target posts | 0.607±0.062 | 0.532±0.042 | 0.987±0.006 | 0.691±0.035 | 0.574±0.081 | 0.857±0.045 | 0.254±0.022 | 0.38 |
| TRIAGE + 50 labelled target posts | 0.607±0.062 | 0.532±0.042 | 0.987±0.006 | 0.691±0.035 | 0.574±0.081 | 0.857±0.045 | 0.254±0.022 | 0.38 |
| TRIAGE-logit (gate weights experts in logit space) | 0.713±0.040 | 0.613±0.035 | 0.960±0.007 | 0.748±0.028 | 0.706±0.043 | 0.853±0.026 | 0.229±0.025 | 0.62 |
| - SML reliability feature | 0.553±0.030 | 0.498±0.017 | 0.985±0.005 | 0.661±0.016 | 0.502±0.043 | 0.797±0.021 | 0.276±0.013 | 0.24 |
| - disagreement signals (pattern + knowledge) | 0.602±0.092 | 0.533±0.067 | 0.984±0.008 | 0.689±0.053 | 0.563±0.115 | 0.864±0.045 | 0.246±0.025 | 0.36 |
| - OOD scores | 0.634±0.090 | 0.555±0.069 | 0.986±0.008 | 0.708±0.052 | 0.605±0.112 | 0.902±0.036 | 0.256±0.026 | 0.58 |
| + prior-shift correction (Saerens EM) | 0.568±0.155 | 0.525±0.115 | 0.984±0.029 | 0.677±0.083 | 0.494±0.215 | 0.857±0.045 | 0.347±0.147 | 0.38 |
| - soft gate (hard routing) | 0.641±0.069 | 0.557±0.052 | 0.976±0.005 | 0.708±0.041 | 0.618±0.083 | 0.790±0.055 | 0.251±0.029 | 0.35 |
| calibration on Fakeddit only (instead of pooled sources) | 0.607±0.062 | 0.532±0.042 | 0.987±0.006 | 0.691±0.035 | 0.574±0.081 | 0.857±0.045 | 0.254±0.022 | 0.38 |
| - evidence (no-retrieval LLM) | 0.589±0.047 | 0.520±0.030 | 0.968±0.004 | 0.676±0.026 | 0.555±0.063 | 0.840±0.030 | 0.236±0.018 | 0.41 |
| Static stacking of the two experts | 0.610±0.034 | 0.532±0.021 | 0.984±0.003 | 0.691±0.018 | 0.580±0.046 | 0.917±0.010 | 0.276±0.014 | - |
| Plain average of the two experts | 0.529±0.025 | 0.484±0.013 | 0.998±0.001 | 0.652±0.012 | 0.461±0.041 | 0.921±0.008 | 0.300±0.008 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.754±0.035 | 0.649±0.034 | 0.972±0.007 | 0.778±0.023 | 0.751±0.038 | 0.944±0.004 | 0.218±0.018 | 1.00 |
| Previous best system, raw (no recalibration) | 0.877±0.006 | 0.882±0.010 | 0.834±0.018 | 0.857±0.008 | 0.874±0.006 | 0.945±0.005 | 0.028±0.008 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.450±0.000 | 0.444±0.000 | 0.973±0.000 | 0.610±0.000 | 0.340±0.000 | 0.666±0.000 | 0.323±0.000 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.456±0.000 | 0.446±0.000 | 0.956±0.000 | 0.608±0.000 | 0.358±0.000 | 0.663±0.000 | 0.281±0.000 | 0.00 |

### Snopes (n=412, fake share 0.709; majority acc 0.709)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.719±0.074 | 0.815±0.056 | 0.782±0.051 | 0.798±0.053 | 0.669±0.088 | 0.704±0.117 | 0.196±0.042 | 0.60 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.805±0.007 | 0.862±0.012 | 0.864±0.027 | 0.863±0.008 | 0.764±0.002 | 0.832±0.005 | 0.230±0.008 | 0.09 |
| TRIAGE + 20 labelled target posts | 0.718±0.073 | 0.814±0.056 | 0.780±0.049 | 0.797±0.052 | 0.668±0.087 | 0.704±0.117 | 0.194±0.041 | 0.60 |
| TRIAGE + 50 labelled target posts | 0.721±0.070 | 0.815±0.055 | 0.786±0.048 | 0.800±0.050 | 0.669±0.085 | 0.703±0.119 | 0.192±0.037 | 0.58 |
| TRIAGE-logit (gate weights experts in logit space) | 0.718±0.072 | 0.815±0.056 | 0.780±0.047 | 0.797±0.051 | 0.668±0.087 | 0.697±0.123 | 0.236±0.093 | 0.60 |
| - SML reliability feature | 0.694±0.012 | 0.784±0.008 | 0.786±0.031 | 0.784±0.013 | 0.628±0.008 | 0.631±0.006 | 0.158±0.014 | 0.73 |
| - disagreement signals (pattern + knowledge) | 0.718±0.069 | 0.808±0.048 | 0.790±0.060 | 0.799±0.051 | 0.664±0.080 | 0.696±0.109 | 0.181±0.037 | 0.62 |
| - OOD scores | 0.714±0.068 | 0.804±0.046 | 0.789±0.062 | 0.796±0.051 | 0.658±0.077 | 0.688±0.099 | 0.183±0.030 | 0.63 |
| + prior-shift correction (Saerens EM) | 0.543±0.230 | 0.434±0.396 | 0.577±0.527 | 0.495±0.452 | 0.385±0.153 | 0.704±0.117 | 0.348±0.289 | 0.60 |
| - soft gate (hard routing) | 0.717±0.071 | 0.815±0.056 | 0.777±0.045 | 0.796±0.050 | 0.666±0.085 | 0.699±0.110 | 0.194±0.039 | 0.60 |
| calibration on Fakeddit only (instead of pooled sources) | 0.619±0.071 | 0.813±0.054 | 0.599±0.073 | 0.689±0.065 | 0.598±0.069 | 0.673±0.088 | 0.287±0.032 | 0.63 |
| - evidence (no-retrieval LLM) | 0.690±0.035 | 0.760±0.018 | 0.827±0.113 | 0.788±0.040 | 0.586±0.025 | 0.689±0.096 | 0.177±0.018 | 0.60 |
| Static stacking of the two experts | 0.611±0.024 | 0.728±0.018 | 0.722±0.023 | 0.725±0.018 | 0.531±0.030 | 0.525±0.027 | 0.190±0.009 | - |
| Plain average of the two experts | 0.710±0.013 | 0.789±0.008 | 0.807±0.034 | 0.798±0.014 | 0.643±0.008 | 0.698±0.008 | 0.150±0.013 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.665±0.008 | 0.771±0.005 | 0.750±0.023 | 0.760±0.010 | 0.602±0.004 | 0.616±0.007 | 0.163±0.015 | 1.00 |
| Previous best system, raw (no recalibration) | 0.556±0.037 | 0.766±0.008 | 0.538±0.077 | 0.629±0.054 | 0.534±0.025 | 0.617±0.017 | 0.281±0.032 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.794±0.000 | 0.876±0.000 | 0.825±0.000 | 0.850±0.000 | 0.760±0.000 | 0.820±0.000 | 0.236±0.000 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.731±0.000 | 0.741±0.000 | 0.952±0.000 | 0.834±0.000 | 0.563±0.000 | 0.795±0.000 | 0.192±0.000 | 0.00 |

### MediaEval (n=627, fake share 0.651; majority acc 0.651)

| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |
|---|---|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.656±0.039 | 0.739±0.021 | 0.730±0.077 | 0.733±0.042 | 0.623±0.034 | 0.688±0.027 | 0.120±0.032 | 0.98 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.630±0.008 | 0.722±0.017 | 0.705±0.044 | 0.712±0.016 | 0.596±0.012 | 0.663±0.006 | 0.099±0.016 | 0.49 |
| TRIAGE + 20 labelled target posts | 0.656±0.039 | 0.739±0.021 | 0.730±0.077 | 0.732±0.042 | 0.622±0.034 | 0.688±0.027 | 0.120±0.032 | 0.98 |
| TRIAGE + 50 labelled target posts | 0.657±0.039 | 0.739±0.022 | 0.732±0.077 | 0.734±0.042 | 0.623±0.035 | 0.688±0.027 | 0.120±0.033 | 0.98 |
| TRIAGE-logit (gate weights experts in logit space) | 0.654±0.039 | 0.741±0.020 | 0.722±0.073 | 0.729±0.041 | 0.623±0.034 | 0.679±0.036 | 0.155±0.051 | 0.92 |
| - SML reliability feature | 0.662±0.036 | 0.744±0.022 | 0.732±0.072 | 0.737±0.038 | 0.629±0.033 | 0.695±0.025 | 0.118±0.035 | 0.93 |
| - disagreement signals (pattern + knowledge) | 0.672±0.048 | 0.757±0.028 | 0.730±0.063 | 0.743±0.043 | 0.645±0.048 | 0.700±0.042 | 0.124±0.017 | 0.97 |
| - OOD scores | 0.654±0.043 | 0.736±0.019 | 0.731±0.083 | 0.732±0.046 | 0.620±0.036 | 0.686±0.026 | 0.119±0.033 | 0.96 |
| + prior-shift correction (Saerens EM) | 0.633±0.085 | 0.709±0.039 | 0.772±0.296 | 0.708±0.137 | 0.532±0.046 | 0.688±0.027 | 0.152±0.048 | 0.98 |
| - soft gate (hard routing) | 0.654±0.037 | 0.740±0.022 | 0.723±0.075 | 0.730±0.041 | 0.622±0.034 | 0.686±0.027 | 0.121±0.031 | 1.00 |
| calibration on Fakeddit only (instead of pooled sources) | 0.553±0.033 | 0.765±0.024 | 0.453±0.055 | 0.568±0.046 | 0.552±0.032 | 0.687±0.027 | 0.228±0.035 | 0.96 |
| - evidence (no-retrieval LLM) | 0.655±0.040 | 0.739±0.021 | 0.725±0.079 | 0.730±0.044 | 0.622±0.035 | 0.686±0.027 | 0.119±0.033 | 0.97 |
| Static stacking of the two experts | 0.613±0.019 | 0.740±0.019 | 0.627±0.045 | 0.678±0.024 | 0.596±0.018 | 0.670±0.023 | 0.141±0.026 | - |
| Plain average of the two experts | 0.630±0.017 | 0.722±0.018 | 0.703±0.050 | 0.712±0.022 | 0.596±0.018 | 0.670±0.024 | 0.107±0.016 | 0.50 |
| Pattern expert only (DA-gated, calibrated) | 0.654±0.036 | 0.740±0.021 | 0.723±0.074 | 0.729±0.040 | 0.621±0.032 | 0.685±0.026 | 0.120±0.031 | 1.00 |
| Previous best system, raw (no recalibration) | 0.547±0.041 | 0.770±0.030 | 0.432±0.066 | 0.552±0.057 | 0.546±0.040 | 0.697±0.041 | 0.271±0.034 | 1.00 |
| Knowledge expert only (evidence LLM, calibrated) | 0.563±0.000 | 0.661±0.000 | 0.674±0.000 | 0.667±0.000 | 0.515±0.000 | 0.592±0.000 | 0.156±0.000 | 0.00 |
| Knowledge expert only (no evidence, calibrated) | 0.525±0.000 | 0.646±0.000 | 0.596±0.000 | 0.620±0.000 | 0.493±0.000 | 0.548±0.000 | 0.183±0.000 | 0.00 |

### Domain-average (unweighted mean over the 3 domains, seed-mean)

| system | avg acc | avg macro-F1 | avg F1 | avg AUC | worst-domain AUC | pooled AUC |
|---|---|---|---|---|---|---|
| TRIAGE (full) | 0.661 | 0.622 | 0.740 | 0.750 | 0.688 | 0.775 |
| TRIAGE-U: unsupervised reliability gate only (no router training) | 0.658 | 0.612 | 0.744 | 0.806 | 0.663 | 0.802 |
| TRIAGE + 20 labelled target posts | 0.660 | 0.621 | 0.740 | 0.750 | 0.688 | 0.775 |
| TRIAGE + 50 labelled target posts | 0.662 | 0.622 | 0.741 | 0.749 | 0.688 | 0.775 |
| TRIAGE-logit (gate weights experts in logit space) | 0.695 | 0.666 | 0.758 | 0.743 | 0.679 | 0.805 |
| - SML reliability feature | 0.636 | 0.587 | 0.727 | 0.708 | 0.631 | 0.718 |
| - disagreement signals (pattern + knowledge) | 0.664 | 0.624 | 0.744 | 0.754 | 0.696 | 0.782 |
| - OOD scores | 0.668 | 0.628 | 0.745 | 0.759 | 0.686 | 0.818 |
| + prior-shift correction (Saerens EM) | 0.581 | 0.470 | 0.627 | 0.750 | 0.688 | 0.741 |
| - soft gate (hard routing) | 0.670 | 0.636 | 0.744 | 0.725 | 0.686 | 0.731 |
| calibration on Fakeddit only (instead of pooled sources) | 0.593 | 0.575 | 0.649 | 0.739 | 0.673 | 0.743 |
| - evidence (no-retrieval LLM) | 0.644 | 0.588 | 0.732 | 0.738 | 0.686 | 0.764 |
| Static stacking of the two experts | 0.611 | 0.569 | 0.698 | 0.704 | 0.525 | 0.817 |
| Plain average of the two experts | 0.623 | 0.567 | 0.720 | 0.763 | 0.670 | 0.809 |
| Pattern expert only (DA-gated, calibrated) | 0.691 | 0.658 | 0.756 | 0.749 | 0.616 | 0.878 |
| Previous best system, raw (no recalibration) | 0.660 | 0.652 | 0.679 | 0.753 | 0.617 | 0.911 |
| Knowledge expert only (evidence LLM, calibrated) | 0.602 | 0.538 | 0.709 | 0.693 | 0.592 | 0.557 |
| Knowledge expert only (no evidence, calibrated) | 0.570 | 0.471 | 0.687 | 0.669 | 0.548 | 0.558 |

### Paired bootstrap, TRIAGE (full) minus system (seed ensembles; 2000 resamples, AUC 500; one-sided p = share of resamples <= 0)

| domain | vs system | d acc (p) | d macro-F1 (p) | d F1 (p) | d AUC (p) |
|---|---|---|---|---|---|
| Fakeddit (post) | TRIAGE-U: unsupervised reliability gate only (no router training) | +0.069 (0.000) | +0.100 (0.000) | +0.034 (0.000) | -0.048 (1.000) |
| Fakeddit (post) | TRIAGE + 20 labelled target posts | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) |
| Fakeddit (post) | TRIAGE + 50 labelled target posts | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) |
| Fakeddit (post) | TRIAGE-logit (gate weights experts in logit space) | -0.129 (1.000) | -0.158 (1.000) | -0.073 (1.000) | +0.004 (0.158) |
| Fakeddit (post) | - SML reliability feature | +0.046 (0.000) | +0.062 (0.000) | +0.025 (0.000) | +0.075 (0.000) |
| Fakeddit (post) | - disagreement signals (pattern + knowledge) | +0.001 (0.407) | +0.001 (0.389) | +0.001 (0.402) | -0.009 (1.000) |
| Fakeddit (post) | - OOD scores | -0.010 (0.999) | -0.013 (1.000) | -0.005 (0.998) | -0.052 (1.000) |
| Fakeddit (post) | + prior-shift correction (Saerens EM) | +0.122 (0.000) | +0.190 (0.000) | +0.059 (0.000) | -0.018 (1.000) |
| Fakeddit (post) | - soft gate (hard routing) | -0.011 (1.000) | -0.015 (1.000) | -0.005 (1.000) | +0.036 (0.000) |
| Fakeddit (post) | calibration on Fakeddit only (instead of pooled sources) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) |
| Fakeddit (post) | - evidence (no-retrieval LLM) | +0.022 (0.000) | +0.025 (0.000) | +0.016 (0.000) | +0.025 (0.000) |
| Fakeddit (post) | Static stacking of the two experts | -0.008 (0.953) | -0.012 (0.979) | -0.003 (0.825) | -0.042 (1.000) |
| Fakeddit (post) | Plain average of the two experts | +0.076 (0.000) | +0.112 (0.000) | +0.038 (0.000) | -0.046 (1.000) |
| Fakeddit (post) | Pattern expert only (DA-gated, calibrated) | -0.161 (1.000) | -0.192 (1.000) | -0.096 (1.000) | -0.070 (1.000) |
| Fakeddit (post) | Previous best system, raw (no recalibration) | -0.283 (1.000) | -0.314 (1.000) | -0.177 (1.000) | -0.069 (1.000) |
| Fakeddit (post) | Knowledge expert only (evidence LLM, calibrated) | +0.151 (0.000) | +0.228 (0.000) | +0.078 (0.000) | +0.213 (0.000) |
| Fakeddit (post) | Knowledge expert only (no evidence, calibrated) | +0.145 (0.000) | +0.209 (0.000) | +0.079 (0.000) | +0.216 (0.000) |
| Snopes (post) | TRIAGE-U: unsupervised reliability gate only (no router training) | -0.119 (1.000) | -0.142 (1.000) | -0.085 (1.000) | -0.161 (1.000) |
| Snopes (post) | TRIAGE + 20 labelled target posts | -0.005 (1.000) | -0.004 (1.000) | -0.004 (1.000) | -0.002 (1.000) |
| Snopes (post) | TRIAGE + 50 labelled target posts | -0.007 (0.951) | -0.005 (0.807) | -0.007 (0.961) | -0.002 (0.740) |
| Snopes (post) | TRIAGE-logit (gate weights experts in logit space) | -0.020 (0.983) | -0.019 (0.967) | -0.016 (0.982) | -0.105 (1.000) |
| Snopes (post) | - SML reliability feature | +0.002 (0.454) | +0.007 (0.275) | -0.000 (0.510) | +0.041 (0.000) |
| Snopes (post) | - disagreement signals (pattern + knowledge) | -0.010 (0.909) | -0.007 (0.779) | -0.009 (0.924) | +0.009 (0.002) |
| Snopes (post) | - OOD scores | -0.003 (0.827) | -0.001 (0.614) | -0.003 (0.841) | +0.013 (0.000) |
| Snopes (post) | + prior-shift correction (Saerens EM) | +0.029 (0.000) | +0.024 (0.002) | +0.026 (0.000) | +0.035 (0.000) |
| Snopes (post) | - soft gate (hard routing) | +0.000 (1.000) | +0.000 (1.000) | +0.000 (1.000) | -0.003 (0.992) |
| Snopes (post) | calibration on Fakeddit only (instead of pooled sources) | +0.133 (0.000) | +0.086 (0.000) | +0.158 (0.000) | -0.010 (0.934) |
| Snopes (post) | - evidence (no-retrieval LLM) | +0.012 (0.118) | +0.019 (0.029) | +0.007 (0.185) | +0.037 (0.000) |
| Snopes (post) | Static stacking of the two experts | +0.076 (0.000) | +0.101 (0.000) | +0.050 (0.001) | +0.150 (0.000) |
| Snopes (post) | Plain average of the two experts | -0.029 (0.995) | -0.025 (0.979) | -0.025 (0.997) | -0.027 (1.000) |
| Snopes (post) | Pattern expert only (DA-gated, calibrated) | +0.024 (0.014) | +0.029 (0.006) | +0.017 (0.021) | +0.056 (0.000) |
| Snopes (post) | Previous best system, raw (no recalibration) | +0.128 (0.000) | +0.089 (0.000) | +0.140 (0.000) | +0.058 (0.000) |
| Snopes (post) | Knowledge expert only (evidence LLM, calibrated) | -0.098 (1.000) | -0.123 (1.000) | -0.066 (1.000) | -0.143 (1.000) |
| Snopes (post) | Knowledge expert only (no evidence, calibrated) | -0.034 (0.898) | +0.073 (0.021) | -0.050 (0.997) | -0.118 (1.000) |
| MediaEval (event-cluster) | TRIAGE-U: unsupervised reliability gate only (no router training) | +0.011 (0.332) | +0.011 (0.309) | +0.010 (0.359) | +0.014 (0.436) |
| MediaEval (event-cluster) | TRIAGE + 20 labelled target posts | -0.002 (0.807) | -0.001 (0.634) | -0.002 (0.841) | -0.000 (0.724) |
| MediaEval (event-cluster) | TRIAGE + 50 labelled target posts | -0.005 (0.913) | -0.003 (0.836) | -0.005 (0.935) | -0.000 (0.498) |
| MediaEval (event-cluster) | TRIAGE-logit (gate weights experts in logit space) | +0.002 (0.430) | +0.001 (0.489) | +0.003 (0.222) | +0.015 (0.088) |
| MediaEval (event-cluster) | - SML reliability feature | -0.004 (0.685) | -0.008 (0.718) | -0.001 (0.552) | -0.010 (0.834) |
| MediaEval (event-cluster) | - disagreement signals (pattern + knowledge) | -0.017 (0.910) | -0.019 (0.947) | -0.014 (0.869) | -0.011 (0.926) |
| MediaEval (event-cluster) | - OOD scores | -0.007 (0.931) | -0.005 (0.865) | -0.007 (0.946) | +0.001 (0.386) |
| MediaEval (event-cluster) | + prior-shift correction (Saerens EM) | -0.085 (0.898) | -0.036 (0.750) | -0.091 (0.953) | +0.003 (0.030) |
| MediaEval (event-cluster) | - soft gate (hard routing) | +0.004 (0.226) | +0.003 (0.226) | +0.004 (0.226) | +0.001 (0.366) |
| MediaEval (event-cluster) | calibration on Fakeddit only (instead of pooled sources) | +0.083 (0.122) | +0.047 (0.196) | +0.148 (0.014) | +0.001 (0.186) |
| MediaEval (event-cluster) | - evidence (no-retrieval LLM) | +0.002 (0.412) | +0.002 (0.300) | +0.001 (0.428) | +0.001 (0.148) |
| MediaEval (event-cluster) | Static stacking of the two experts | +0.020 (0.276) | +0.003 (0.433) | +0.035 (0.169) | +0.010 (0.454) |
| MediaEval (event-cluster) | Plain average of the two experts | +0.005 (0.389) | +0.006 (0.362) | +0.004 (0.417) | +0.009 (0.462) |
| MediaEval (event-cluster) | Pattern expert only (DA-gated, calibrated) | +0.005 (0.123) | +0.005 (0.096) | +0.004 (0.130) | +0.003 (0.180) |
| MediaEval (event-cluster) | Previous best system, raw (no recalibration) | +0.096 (0.103) | +0.060 (0.152) | +0.170 (0.011) | -0.009 (0.884) |
| MediaEval (event-cluster) | Knowledge expert only (evidence LLM, calibrated) | +0.066 (0.210) | +0.076 (0.186) | +0.046 (0.248) | +0.070 (0.260) |
| MediaEval (event-cluster) | Knowledge expert only (no evidence, calibrated) | +0.102 (0.132) | +0.092 (0.170) | +0.091 (0.117) | +0.109 (0.212) |

Router coefficients (standardised; positive = trust the pattern expert more), mean over seeds x folds: maha_joint +0.74, knn_joint -0.02, knn_img +0.01, knn_txt +0.36, conf_pat +0.28, conf_know -0.21, gap -0.17, dis_pat -0.45, dis_know +0.49, rel +0.67, loglen +0.21
codes S00 TRIAGE (full) | S01 TRIAGE-U: unsupervised reliability gate only (no router training) | S02 TRIAGE + 20 labelled target posts | S03 TRIAGE + 50 labelled target posts | S04 TRIAGE-logit (gate weights experts in logit space) | S05 - SML reliability feature | S06 - disagreement signals (pattern + knowledge) | S07 - OOD scores | S08 + prior-shift correction (Saerens EM) | S09 - soft gate (hard routing) | S10 calibration on Fakeddit only (instead of pooled sources) | S11 - evidence (no-retrieval LLM) | S12 Static stacking of the two experts | S13 Plain average of the two experts | S14 Pattern expert only (DA-gated, calibrated) | S15 Previous best system, raw (no recalibration) | S16 Knowledge expert only (evidence LLM, calibrated) | S17 Knowledge expert only (no evidence, calibrated)

## Selective prediction (LODO-shift, TRIAGE full, seed ensemble): accuracy | macro-F1 at coverage

| domain | abstention signal | 100% | 90% | 80% | 70% | 50% |
|---|---|---|---|---|---|---|
| Fakeddit | low confidence | 0.880 / 0.879 | 0.914 / 0.913 | 0.937 / 0.936 | 0.955 / 0.954 | 0.977 / 0.977 |
| Fakeddit | pattern-model disagreement | 0.880 / 0.879 | 0.893 / 0.893 | 0.904 / 0.904 | 0.919 / 0.919 | 0.949 / 0.948 |
| Fakeddit | expert-expert gap | 0.880 / 0.879 | 0.869 / 0.869 | 0.857 / 0.857 | 0.840 / 0.839 | 0.797 / 0.790 |
| Snopes | low confidence | 0.697 / 0.637 | 0.720 / 0.659 | 0.745 / 0.672 | 0.753 / 0.681 | 0.757 / 0.660 |
| Snopes | pattern-model disagreement | 0.697 / 0.637 | 0.687 / 0.631 | 0.676 / 0.623 | 0.688 / 0.643 | 0.680 / 0.643 |
| Snopes | expert-expert gap | 0.697 / 0.637 | 0.733 / 0.674 | 0.733 / 0.683 | 0.719 / 0.674 | 0.757 / 0.717 |
| MediaEval | low confidence | 0.643 / 0.612 | 0.681 / 0.648 | 0.721 / 0.690 | 0.752 / 0.721 | 0.783 / 0.749 |
| MediaEval | pattern-model disagreement | 0.643 / 0.612 | 0.645 / 0.617 | 0.659 / 0.633 | 0.681 / 0.660 | 0.726 / 0.698 |
| MediaEval | expert-expert gap | 0.643 / 0.612 | 0.635 / 0.597 | 0.620 / 0.577 | 0.599 / 0.557 | 0.605 / 0.550 |

DA-gate mean weight per base model on Fakeddit test: fusionme_all_mlp 0.86, siglipme_lora 0.67, clipLme_lora 0.69, b32me_lora 0.73, Q3 1.45, ext_imgonly 1.17, ext_textonly 1.43