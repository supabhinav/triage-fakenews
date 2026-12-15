# Week 5, run 10: SigLIP-so400m LoRA v2 (3 Dec 2026)

**Setup:** LoRA r8 on q, k, v, out_proj, fc1 and fc2 in both towers, LoRA lr 2e-4, up to 5 epochs, patience 2. This is the same MLP head on [v, t, v·t] as run 7 (r16 on q and v only). It takes about 17.5 min per epoch and about 75 min per seed on a T4.

**Code:** `week5_siglip2_lora.py`.

**Results:** Fakeddit test at threshold 0.5. Numbers are 5-seed means, and "ens" is the 5-seed probability average.

| Model | Acc (±sd) | Fake P | Fake R | Fake-F1 | Macro-F1 | AUC | Snopes AUC | Ens acc | Ens P | Ens F1 | Ens AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SigLIP LoRA v1 (run 7, r16 q,v) | 0.851 ± 0.005 | 0.854 | 0.801 | 0.827 | 0.848 | 0.927 | 0.579 | 0.860 | 0.863 | 0.836 | 0.931 |
| **SigLIP LoRA v2 (all layers, r8)** | **0.859 ± 0.004** | **0.871** | 0.799 | **0.833** | **0.855** | **0.931** | 0.555 | **0.867** | **0.882** | **0.843** | **0.938** |
| Late: all+MLP + SigLIP v2 + Qwen-3B | 0.877 ± 0.002 | 0.882 | 0.833 | 0.857 | 0.874 | 0.947 | 0.615 | 0.880 | 0.887 | 0.860 | 0.951 |
| FULL (run 9) + SigLIP v2 (6 inputs) | 0.885 ± 0.003 | 0.892 | 0.842 | 0.866 | 0.883 | 0.953 | 0.640 | 0.889 | 0.895 | 0.871 | 0.956 |
| Same, without Qwen-3B | 0.874 | 0.885 | 0.824 | 0.853 | 0.872 | 0.945 | 0.576 | 0.879 | 0.892 | 0.858 | 0.949 |

**Notes**
- Adapting all layers helps SigLIP on its own: +0.008 accuracy and +0.017 precision over v1. It now sits on par with CLIP-L LoRA (0.861).
- In the full stack, SigLIP v2 adds about +0.001 accuracy, which is within seed noise. The stack has saturated for vision backbones. Further gains need a different kind of signal, not another image-text encoder.
- Run 11 (CLIP-L LoRA v2, same all-layer recipe) is training. The ablation and significance analysis will be re-run once it finishes.
