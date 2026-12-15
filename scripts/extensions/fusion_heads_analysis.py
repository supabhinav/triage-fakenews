# Dec 12: cross-attention and bilinear (MFB) fusion heads vs the concat/gated heads, alone and inside the late-fusion stack.
# Reuses helper code from ext_analysis.py (everything before its Table A). Writes results/ext/fusion_heads.md; prints FHX> lines.
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext_analysis.py')).read(); exec(src[:src.index('# ---------------- Table A')])
NAMES = {'base': 'concat + MLP (all+MLP)', 'gated': 'gated ICG (+cap+OCR+cons)', 'cons': 'concat + consistency', 'xattn': 'cross-attention', 'bilinear': 'bilinear (MFB)',
         'xattn_cons': 'cross-attention + consistency', 'bilinear_cons': 'bilinear (MFB) + consistency'}
say('## Fusion heads (Fakeddit test 4210; Snopes 412 and MediaEval-EN zero-shot; frozen CLIP B/32 + SigLIP features)')
rows, ENS = [], {}
for v, nm in NAMES.items():
    t = f'ext_{v}'; S = seeds(t, ('probs_', 'probs_snopes_', 'probs_me_'))
    if not S: continue
    M = pd.DataFrame([met(yte, ld('probs_', t, s)) for s in S]); ENS[v] = np.mean([ld('probs_', t, s) for s in S], 0)
    snp = [ld('probs_snopes_', t, s) for s in S]; mep = [ld('probs_me_', t, s)[EN] for s in S]
    rows.append({'head': nm, 'seeds': len(S), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'Snopes AUC': f3(np.mean([roc_auc_score(ysn, p) for p in snp])),
                 'ME AUC': f3(np.mean([roc_auc_score(yme, p) for p in mep]))})
table(rows, ['head', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
say('\nPaired bootstrap (seed ensembles) vs concat + MLP:')
for v in ENS:
    if v != 'base' and 'base' in ENS: say(f'- {NAMES[v]}: ' + fmt_boot(boot(ENS[v], ENS['base'])))
for a, b in (('xattn_cons', 'cons'), ('bilinear_cons', 'cons')):
    if a in ENS and b in ENS: say(f'- {NAMES[a]} vs {NAMES[b]}: ' + fmt_boot(boot(ENS[a], ENS[b])))
AV = {t: [s for s in range(5) if path('probs_', t, s) and path('probs_val_', t, s)] for t in ('fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'qvl3b_lora')}
say('\nSeeds per component: ' + str(AV))
FULL = ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3'] if len(AV['siglip_lora']) < 2 else ['fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'Q3']
def swap(l, a, b): return [b if x == a else x for x in l]
FULLQ = FULL + ['qvl3b_lora']
STK = {'FULL': FULL, 'FULL, fusion -> cross-attention': swap(FULL, 'fusion_all_mlp', 'ext_xattn'), 'FULL, fusion -> bilinear': swap(FULL, 'fusion_all_mlp', 'ext_bilinear'),
       'FULL + cross-attention head': FULL + ['ext_xattn'], 'FULL + bilinear head': FULL + ['ext_bilinear'],
       'FULL+QVL-LoRA (4k best)': FULLQ, 'FULL+QVL, fusion -> cross-attention': swap(FULLQ, 'fusion_all_mlp', 'ext_xattn'),
       'FULL+QVL, fusion -> bilinear': swap(FULLQ, 'fusion_all_mlp', 'ext_bilinear'), 'FULL+QVL + cross-attn + bilinear': FULLQ + ['ext_xattn', 'ext_bilinear']}
say('\n## Late-fusion stacks (per-seed LR on val logits); FULL = ' + ' + '.join(FULL))
rows, SE = [], {}
for nm, comps in STK.items():
    try: S, PT, PS, PM, w = stack(comps)
    except Exception as e: say(f'- skip {nm}: {e!r}'); continue
    if not len(S): say(f'- skip {nm}: no common seeds'); continue
    M = pd.DataFrame([met(yte, p) for p in PT]); e = met(yte, PT.mean(0)); SE[nm] = (S, PT)
    rows.append({'stack': nm, 'seeds': str(S), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'ens acc': f3(e['acc']), 'ens F1': f3(e['F1']),
                 'Snopes AUC': f3(np.mean([roc_auc_score(ysn, p) for p in PS])), 'LR weights': np.round(w, 2).tolist()})
table(rows, ['stack', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'ens acc', 'ens F1', 'Snopes AUC', 'LR weights'])
say('\nPaired bootstrap vs the matching baseline stack (same seeds only):')
for nm, (S, PT) in SE.items():
    b = 'FULL+QVL-LoRA (4k best)' if 'QVL' in nm else 'FULL'
    if nm == b or b not in SE: continue
    Sb, PTb = SE[b]; com = [s for s in S if s in Sb]
    if com: say(f'- {nm} vs {b} (seeds {com}): ' + fmt_boot(boot(np.mean([PT[S.index(s)] for s in com], 0), np.mean([PTb[Sb.index(s)] for s in com], 0))))
open(f'{RX}/fusion_heads.md', 'w').write('\n'.join(OUT)); print('FHX> done', flush=True)
