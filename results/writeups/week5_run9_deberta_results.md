# Week 5, run 9: DeBERTa-v3-large text-only, stacked into late fusion (3 Dec 2026)

**Model and training:** microsoft/deberta-v3-large, fine-tuned on post titles only. Settings: lr 1e-5, batch 16, up to 5 epochs with patience 2, max_len 96, fp32 weights with AMP. It takes about 80 s per epoch on a T4.

**Code:** `week5_deberta_ft.py`. The analysis uses the same `week5_w10s_analysis.py` as before.

**Evaluation:** Fakeddit test, threshold 0.5. Numbers are the mean ± sd over 5 seeds, and "ens" is the 5-seed probability average.

| Model | Acc | Fake P | Fake R | Fake-F1 | Macro-F1 | AUC | Snopes AUC | Ens acc | Ens P | Ens F1 | Ens AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DeBERTa-v3-large alone (text) | 0.820 ± 0.005 | 0.825 ± 0.023 | 0.754 | 0.787 | 0.816 | 0.890 | 0.563 | 0.833 | 0.846 | 0.801 | 0.906 |
| all+MLP + DeBERTa + Qwen-3B | 0.874 | 0.877 | 0.832 | 0.854 | 0.872 | 0.944 | 0.606 | 0.880 | 0.887 | 0.861 | 0.948 |
| all+MLP + CLIP-L + Qwen-3B (run 8) | 0.880 ± 0.003 | 0.887 ± 0.009 | 0.834 | 0.860 | 0.877 | 0.950 | 0.629 | 0.885 | 0.893 | 0.866 | 0.953 |
| **all+MLP + SigLIP + CLIP-L + DeBERTa + Qwen-3B** | **0.884 ± 0.004** | **0.890 ± 0.012** | **0.841** | **0.865** | **0.881** | **0.952** | **0.642** | **0.888** | **0.894** | **0.870** | **0.955** |
| all+MLP + SigLIP + CLIP-L + DeBERTa (no Qwen) | 0.874 | 0.883 | 0.824 | 0.852 | 0.871 | 0.945 | 0.577 | 0.879 | 0.891 | 0.858 | 0.948 |

**Bootstrap against the week-3 fusion.** This compares the 5-input stack with the week-3 late fusion, over 2,000 resamples:

| Metric | Change | 95% CI | p |
|---|---|---|---|
| Accuracy | +0.0181 | [0.0132, 0.0232] | < 0.001 |
| AUC | +0.0140 | [0.0112, 0.0166] | < 0.001 |
| Fake-F1 | +0.0215 | [0.0157, 0.0278] | < 0.001 |

## Notes
- Text alone (0.820) already comes close to the paper's multimodal ~0.83. It is the weakest of our fine-tuned models, though.
- **Stack weights:** in the full stack, the logistic regression gives DeBERTa about zero weight (-0.02 on seed 0). The weights for the other inputs are all+MLP 0.48, CLIP-L 0.17, SigLIP 0.05 and Qwen 0.35. The +0.003 accuracy over run 8's 4-input stack is therefore small and within seed noise. I did not bootstrap it on its own. The text signal is already covered by the CLIP and SigLIP text towers and by Qwen.
- Qwen-3B is still essential. Dropping it costs about 1 point of accuracy and 6 points of Snopes AUC.
- All of the paper's metrics stay beaten. The best mean is 0.884 acc / 0.890 P / 0.841 R / 0.865 F1, and the ensemble reaches 0.888 / 0.894 / 0.848 / 0.870.
