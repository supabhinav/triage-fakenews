# px512 ablation: Qwen2.5-VL-3B LoRA trained at 512 px on 20k posts vs 256 px, alone and in the 20k stack. Writes results/px512_tables.md.
# Reuses the helpers of round2_analysis.py (everything before its Round 2 section). CPU only.
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'round2_analysis.py')).read()
exec(src[:src.index('# ---------------- Round 2')])
P = 'sc20000_qvl3b_px512_lora'
F20 = ['sc20000_fusion_all_mlp', 'sc20000_clipL', 'sc20000_deberta', 'Q3']; T20 = 'sc20000_qvl3b_lora'
B20 = '20k stack + QVL(20k) 256px'
say('# px512 (QVL-3B LoRA trained at 512*28*28 px on 20k), Dec 13')
rows = []
for t in (T20, P):
    for s in range(5):
        p = ld('probs_', t, s)
        if p is None: continue
        m = met(yte, p); r = {'model': f'{t} s{s}', **{k: f3(v) for k, v in m.items()}}
        if path('probs_snopes_', t, s): r['Snopes AUC'] = f3(roc_auc_score(ysn, ld('probs_snopes_', t, s)))
        if path('probs_me_', t, s): r['ME AUC'] = f3(roc_auc_score(yme, ld('probs_me_', t, s)[EN]))
        rows.append(r)
table(rows, ['model', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
Sx = [s for s in range(5) if path('probs_', P, s)]
say(f'- bootstrap px512 vs 256px single model (seed-mean over {Sx}): ' + fmt_boot(boot(np.mean([ld("probs_", P, s) for s in Sx], 0), np.mean([ld("probs_", T20, s) for s in Sx], 0))))
say('\n## 20k stacks, seeds 0-1')
run_stacks({B20: F20 + [T20], '20k stack + QVL@512 (swap)': F20 + [P], '20k stack + QVL(20k) + QVL@512': F20 + [T20, P]}, B20, set(Sx))
open(f'{RES}/px512_tables.md', 'w').write('\n'.join(OUT)); print('PX512 ANALYSIS DONE')
