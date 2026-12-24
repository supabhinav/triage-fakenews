# FineFake scores for the TRIAGE pattern members ext_imgonly / ext_textonly. analyze() had stood in fusionme_imgonly/textonly heads,
# but they do not reproduce the stored ext scores (mean abs diff .06-.09 on Fakeddit check posts), so its check stopped the analysis.
# Here the original ext_fusion.py recipe (same blocks, splits, seeds, normalisation, training loop) is rerun and also applied to FineFake features.
# Output ff/results/probs_me_ext_<v>_s<seed>.npy; prints the reproduction error against the stored Fakeddit test scores.
import os, sys, numpy as np, pandas as pd
W = os.environ.setdefault('W', '/kaggle/working'); os.environ.setdefault('FND_WORK', W); HERE = os.path.dirname(os.path.abspath(__file__)); EXT_DIR = os.path.join(HERE, '..', '..', 'extensions'); sys.path.insert(0, EXT_DIR)
src = open(os.path.join(EXT_DIR, 'ext_fusion.py')).read(); exec(src[:src.index('TE, SN, ME =')]); FD = f'{W}/ff'      # after exec: ext_fusion binds F to torch.nn.functional
ff = pd.read_csv(f'{FD}/data/mediaeval_clean.csv', dtype={'id': str}); lab.update(dict(zip(ff.id, ff.label)))
for name, path in (('c32', f'{FD}/features/me_clip_b32.npz'), ('sig', f'{FD}/features/me_siglip_so400m.npz')):
    d = L(path); ids = [str(i) for i in d.pop('ids')]; F_[name]['ff'] = d
    for j, i in enumerate(ids): F_[name]['pos'][i] = ('ff', j)
TE = [str(i) for i in SPL['test']]; out = []
for v in ('imgonly', 'textonly'):
    for s in range(5):
        Xtr, sl, ytr = build(VAR[v], SPL[f'train_{s}']); Xva, _, yva = build(VAR[v], SPL[f'val_{s}']); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; nz = lambda X: (X - mu) / sd
        m = train(MLP(Xtr.shape[1]), nz(Xtr), ytr, nz(Xva), yva, s)
        pt = pred(m, nz(build(VAR[v], TE)[0])); st = np.load(f'{RES}/probs_ext_{v}_s{s}.npy'); pf = pred(m, nz(build(VAR[v], list(ff.id))[0]))
        np.save(f'{FD}/results/probs_me_ext_{v}_s{s}.npy', pf); out.append(f'{v} s{s} test mean abs diff vs stored {np.abs(pt - st).mean():.4f}')
        print(out[-1], flush=True)
open(f'{FD}/results/ff_ext_check.txt', 'w').write('\n'.join(out)); print('FF_EXT DONE', flush=True)      # in the paper run seed 0 of imgonly did not match; its FineFake file was removed, so analyze uses seeds 1-4
