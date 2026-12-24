# Unused-Fakeddit test (PROTOCOL.md, run A). Original scoring scripts are reused unchanged except for paths:
# the new posts take the place of the MediaEval table in a separate workspace ($W/fresh), so nothing in $W/results is touched.
# usage: python fresh_fd.py sample (CPU) | fusion | fusion20 | q3 | lora <b32|siglip|clipL> | qvl | analyze (CPU)
import os, sys, re, io, glob, json, shutil, subprocess, time
import numpy as np, pandas as pd
W = os.environ.get('W', '/kaggle/working'); F = f"{W}/{os.environ.get('FWS', 'fresh')}"; HERE = os.path.dirname(os.path.abspath(__file__))
IMG, TSV, SEED = os.environ.get('FRESH_IMG', f'{F}/img'), os.environ.get('FRESH_TSV') or next((d for d in ('/tmp/fakeddit_tsv', f'{W}/fakeddit_tsv', f'{W}/data/fakeddit_tsv') if glob.glob(f'{d}/**/*test*.tsv', recursive=True)), '/tmp/fakeddit_tsv'), 20261223
N, FR, NCHK = int(os.environ.get('N_FRESH', 3000)), .442, 100
for d in ('data', 'features', 'results', 'ckpt', 'code'): os.makedirs(f'{F}/{d}', exist_ok=True)
norm = lambda s: re.sub(r'[^a-z0-9 ]', '', str(s).lower()).strip()
TAG = {'b32': 'b32me_lora', 'siglip': 'siglipme_lora', 'clipL': 'clipLme_lora'}
def patched(name, subs=()):
    s = open(f'{HERE}/{name}.py').read(); subs = (("W = '/kaggle/working'", f"W = '{F}'"),) + tuple(subs)
    for a, b in subs:
        assert a in s, f'{name}: cannot patch {a!r}'
        s = s.replace(a, b)
    open(f'{F}/code/{name}.py', 'w').write(s); sys.path.insert(0, f'{F}/code')
def dhash(p):
    from PIL import Image
    try: a = np.asarray(Image.open(p).convert('L').resize((9, 8)), int)
    except Exception: return None
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())
POP = np.array([bin(i).count('1') for i in range(256)])
def near(h, H): return len(H) > 0 and POP[np.bitwise_xor(np.asarray(H), h)].sum(1).min() <= 4
def sample():
    import requests; from PIL import Image, ImageFile; from concurrent.futures import ThreadPoolExecutor
    ImageFile.LOAD_TRUNCATED_IMAGES = True; os.makedirs(IMG, exist_ok=True); os.makedirs(TSV, exist_ok=True)
    out = f'{F}/data/mediaeval_clean.csv'
    if os.path.exists(out) and pd.read_csv(out).image_path.map(os.path.exists).all(): print('sample cached'); return
    find = lambda k: [f for f in glob.glob(f'{TSV}/**/*.tsv', recursive=True) if 'multimodal' in os.path.basename(f) and k in os.path.basename(f)]
    if not find('test'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
        subprocess.run(['gdown', '--folder', 'https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm', '-O', TSV, '--remaining-ok'])
    assert find('test'), f'no multimodal test tsv in {TSV}'
    for f in ('fakeddit_clean.csv', 'snopes_clean.csv', 'splits.json'): shutil.copy(f'{W}/data/{f}', f'{F}/data/{f}')
    rd = lambda f, **k: pd.read_csv(f, sep='\t', dtype=str, on_bad_lines='skip', **k)
    te = rd(find('test')[0]); df = pd.read_csv(f'{W}/data/fakeddit_clean.csv', dtype={'id': str}); used = [df]
    assert os.path.exists(f'{W}/data/fd20k.csv') or os.environ.get('NO20K'), 'fd20k.csv missing (set NO20K=1: the official train split is disjoint by id)'
    if os.path.exists(f'{W}/data/fd20k.csv'): 
        x = pd.read_csv(f'{W}/data/fd20k.csv', dtype={'id': str}); alt = next((d for d in ('/tmp/fd20k_img', f'{W}/fd20k_img', f'{W}/data/fd20k_img') if glob.glob(f'{d}/*.jpg')), None)
        if alt: x['image_path'] = alt + '/' + x.id + '.jpg'
        used.append(x)
    ids = set().union(*[set(u.id) for u in used]); ttl = set().union(*[set(u.text.map(norm)) for u in used]); urls = set()
    for k in ('train', 'valid', 'test'):
        for f in find(k): x = rd(f, usecols=['id', 'image_url']); urls |= set(x[x.id.isin(ids)].image_url.dropna())
    te['text'] = te.clean_title.fillna(''); te['nt'] = te.text.map(norm); te['label'] = (te['2_way_label'].astype(int) == 0).astype(int)
    log = {'official test': len(te)}
    p = te[~te.id.isin(ids)]; log['id not used'] = len(p); p = p[~p.nt.isin(ttl) & (p.nt.str.len() > 0)]; log['title not used'] = len(p)
    p = p[p.image_url.notna() & ~p.image_url.isin(urls)].drop_duplicates('nt').drop_duplicates('image_url'); log['url not used, unique'] = len(p)
    S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0 (research dataset fetch)'      # same fetch rule as fd20k_prep.py
    def fetch(r):
        o = f'{IMG}/{r.id}.jpg'
        try:
            if not os.path.exists(o):
                q = S.get(r.image_url.replace('http://', 'https://'), timeout=15)
                if q.status_code != 200 or 'removed' in q.url or len(q.content) < 2000: return None
                im = Image.open(io.BytesIO(q.content)).convert('RGB')
                if min(im.size) < 32: return None
                im.thumbnail((512, 512)); im.save(o, quality=90)
            return r.id, dhash(o)
        except Exception: return None
    H = [h for h in map(dhash, pd.concat([u.image_path for u in used if u is df])) if h is not None]; nh = len(H); keep = []; tried = dead = dup = 0
    if len(used) > 1: H += [h for h in map(dhash, used[1].image_path[used[1].image_path.map(os.path.exists)]) if h is not None]
    print('image hashes of used posts', nh, len(H), flush=True); assert nh > .95 * len(df), 'Fakeddit images missing in /tmp/raw'
    for lab, want in ((1, round(N * FR)), (0, N - round(N * FR))):
        c = p[p.label == lab].sample(frac=1, random_state=SEED); got = pos = 0
        while got < want and pos < len(c):
            ch = c.iloc[pos:pos + 800]; pos += len(ch)
            with ThreadPoolExecutor(48) as ex: R = list(ex.map(fetch, ch.itertuples()))
            for r in R:
                if got == want: break
                tried += 1
                if r is None or r[1] is None: dead += 1; continue
                if near(r[1], H): dup += 1; continue
                H.append(r[1]); keep.append(r[0]); got += 1
            print(f'label {lab}: {got}/{want} after {pos}', flush=True)
    log.update(tried=tried, dead_image=dead, near_duplicate_image=dup, kept=len(keep))
    a = p[p.id.isin(set(keep))].copy(); a['image_path'] = IMG + '/' + a.id + '.jpg'; a['en'] = 1; a['src'] = a.id; a['id'] = 'fr_' + a.id
    spl = json.load(open(f'{W}/data/splits.json')); k = df[df.id.isin({str(i) for i in spl['test']})].sample(NCHK, random_state=SEED).copy()
    k['en'] = 0; k['src'] = k.id; k['id'] = 'chk_' + k.id
    cols = ['id', 'text', 'label', 'image_path', 'en', 'src', 'subreddit', '6_way_label']
    for c in cols:
        for x in (a, k):
            if c not in x: x[c] = ''
    d = pd.concat([a[cols], k[cols]]); d['image_id'] = d.id; d['event'] = d.id; d.to_csv(out, index=False)
    json.dump(log, open(f'{F}/results/sample_log.json', 'w'), indent=1); print(log, 'fake share', a.label.mean().round(3), 'SAMPLE DONE', flush=True)
def fusion(extra=()):
    for f in ('clip_b32', 'siglip_so400m', 'snopes_clip_b32', 'snopes_siglip_so400m'):
        if os.path.exists(f'{W}/features/{f}.npz') and not os.path.exists(f'{F}/features/{f}.npz'): os.symlink(f'{W}/features/{f}.npz', f'{F}/features/{f}.npz')
    patched('fusion_me', extra); import fusion_me  # noqa: F401  (heads are refitted from cached features with the original seeds)
def q3():
    # shared model cache is left alone: another job may be using it
    patched('llm_me', ((", ['post_fake', 'claim_true', 'claim_text'], sc_vl", ", ['claim_true'], sc_vl"), ('del model; free(mid);', 'del model;')))
    sys.argv = ['llm_me', 'vl3b']; import llm_me  # noqa: F401
LORA = {'b32': ['b32me_lora', 'sc20000_b32'], 'siglip': ['siglipme_lora'], 'clipL': ['clipLme_lora', 'sc20000_clipL']}
QV = ['qvl3b_lora', 'sc20000_qvl3b_lora']; SEEDS = (0, 1, 2)
def have(tag): return [s for s in SEEDS if os.path.exists(f'{W}/ckpt/{tag}_s{s}.pt') and all(os.path.exists(f'{W}/results/{p}{tag}_s{s}.npy') for p in ('probs_', 'probs_val_'))]
def fusion20():
    for f in ('fd20k.csv', 'scale_splits.json'): shutil.copy(f'{W}/data/{f}', f'{F}/data/{f}')
    for f in ('fd20k_clip_b32', 'fd20k_siglip_so400m'):
        if not os.path.exists(f'{F}/features/{f}.npz'): os.symlink(f'{W}/features/{f}.npz', f'{F}/features/{f}.npz')
    patched('scale_fusion', (("sizes = sorted({int(k.split('_')[1]) for k in SC})", 'sizes = [20000]'),)); import scale_fusion  # noqa: F401
def lora(arch):
    patched('lora_me'); sys.argv = ['lora_me', arch]; import torch, lora_me as L       # the 20k models use the identical network class
    for t in LORA[arch]:
        assert have(t), f'no checkpoint for {t}'
        for s in have(t):
            n = f'{t}_s{s}'
            if os.path.exists(f'{F}/results/probs_me_{n}.npy'): print('skip', n); continue
            m = L.M(); sd = torch.load(f'{W}/ckpt/{n}.pt', map_location='cpu'); r = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            assert not r.unexpected_keys, 'checkpoint keys did not match'
            m = m.cuda()
            for q in m.parameters():
                if q.requires_grad: q.data = q.data.float()
            np.save(f'{F}/results/probs_me_{n}.npy', L.predict(m, L.me.id.tolist()))
            for pre in ('probs_', 'probs_val_'): shutil.copy(f'{W}/results/{pre}{n}.npy', f'{F}/results/')
            print(n, 'scored', flush=True); del m; torch.cuda.empty_cache()
def qvl():
    patched('qvl_lora'); sys.argv = ['qvl_lora']; import torch, qvl_lora as Q
    from transformers import Qwen2_5_VLForConditionalGeneration as C; from peft import LoraConfig, get_peft_model
    for n in [f'{t}_s{s}' for t in QV for s in have(t)]:
        if os.path.exists(f'{F}/results/probs_me_{n}.npy'): continue
        b = C.from_pretrained(Q.MID, torch_dtype=torch.float16, device_map='cuda', low_cpu_mem_usage=True, attn_implementation='sdpa')
        m = get_peft_model(b, LoraConfig(r=Q.R, lora_alpha=2 * Q.R, lora_dropout=.05, bias='none', target_modules=r'^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'))
        r = m.load_state_dict(torch.load(f'{W}/ckpt/{n}.pt', map_location='cpu'), strict=False); assert not r.unexpected_keys
        m.half(); np.save(f'{F}/results/probs_me_{n}.npy', Q.predict(m, Q.me.id.tolist()))
        for pre in ('probs_', 'probs_val_'): shutil.copy(f'{W}/results/{pre}{n}.npy', f'{F}/results/')
        print(n, 'scored', flush=True); del m, b; torch.cuda.empty_cache()
def analyze():
    from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score; from scipy.stats import rankdata
    R = f'{F}/results'; B = int(os.environ.get('B', 10000)); rng = np.random.default_rng(0); OUT = []
    def say(s): print(s, flush=True); OUT.append(s)
    df = pd.read_csv(f'{W}/data/fakeddit_clean.csv', dtype={'id': str}); lab = dict(zip(df.id, df.label)); SPL = json.load(open(f'{W}/data/splits.json'))
    me = pd.read_csv(f'{F}/data/mediaeval_clean.csv', dtype={'id': str, 'src': str}); new = me.en.values == 1; TE = [str(i) for i in SPL['test']]; pos = {i: k for k, i in enumerate(TE)}
    ck = np.array([pos[i] for i in me.src[~new]]); Y = {'old': np.array([lab[i] for i in TE]), 'new': me.label.values[new]}
    qo = pd.read_csv(f'{W}/results/qwen_fakeddit_claim_true.csv', dtype={'id': str}).drop_duplicates('id'); QO = dict(zip(qo.id, qo.p_fake.fillna(.5)))
    qn = pd.read_csv(f'{R}/qwen_me_claim_true.csv', dtype={'id': str}); QN = qn.set_index('id').p_fake.reindex(me.id).fillna(.5).values
    def P(t, s, part):
        if t == 'Q3': return QN if part == 'me' else np.array([QO.get(i, .5) for i in (TE if part == 'test' else [str(i) for i in SPL[f'val_{s}']])])
        return np.load(f'{R}/' + {'me': 'probs_me_', 'test': 'probs_', 'val': 'probs_val_'}[part] + f'{t}_s{s}.npy')
    ok = lambda t, s: t == 'Q3' or all(os.path.exists(f'{R}/{p}{t}_s{s}.npy') for p in ('probs_me_', 'probs_', 'probs_val_'))
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    FU = 'fusionme_all_mlp'; ST = [FU, TAG['siglip'], TAG['clipL'], 'Q3']
    SYS = {'1 CLIP LoRA (base paper)': [TAG['b32']], '2 frozen fusion': [FU], '3 stack 4k': ST, '4 stack 4k + QVL': ST + ['qvl3b_lora'],
           '5 CLIP LoRA 20k': ['sc20000_b32'], '6 stack 20k + QVL': ['sc20000_fusion_all_mlp', 'sc20000_clipL', 'Q3', 'sc20000_qvl3b_lora']}
    bad = False
    for t in sorted({c for v in SYS.values() for c in v}):
        for s in SEEDS:
            if t == 'Q3' and s or not ok(t, s): continue
            d = np.abs(P(t, s, 'me')[~new] - P(t, s, 'test')[ck]).mean(); bad |= d > .02; say(f'check {t} s{s} mean abs diff {d:.4f}' + (' BROKEN' if d > .02 else ''))
    if bad: say('STOP: rescoring does not reproduce stored scores; new-post results not computed'); open(f'{R}/fresh_summary.txt', 'w').write('\n'.join(OUT)); return
    Z, rows = {}, []
    for n, cs in SYS.items():
        for s in [s for s in SEEDS if all(ok(c, s) for c in cs)]:
            X = {k: np.column_stack([lg(P(c, s, k)) for c in cs]) for k in ('val', 'test', 'me')}
            if len(cs) == 1: q = {k: P(cs[0], s, k) for k in ('test', 'me')}
            else: m = LogisticRegression(max_iter=2000).fit(X['val'], [lab[str(i)] for i in SPL[f'val_{s}']]); q = {k: m.predict_proba(X[k])[:, 1] for k in ('test', 'me')}
            Z[n, s] = {'old': q['test'], 'new': q['me'][new]}
    def met(y, p):
        h = p >= .5; tp = (h & (y == 1)).sum(); pr, rc = tp / max(h.sum(), 1), tp / (y == 1).sum(); return dict(acc=(h == y).mean(), P=pr, R=rc, F1=2 * tp / (h.sum() + (y == 1).sum()), AUC=roc_auc_score(y, p))
    for (n, s), q in Z.items():
        for k in q: rows.append(dict(system=n, seed=s, test=k, n=len(Y[k]), **met(Y[k], q[k])))
    T = pd.DataFrame(rows); T.to_csv(f'{R}/fresh_metrics.csv', index=False); g = T.groupby(['system', 'test'])
    for (n, k), x in g: say(f'{n} | {k} n{x.n.iloc[0]} seeds {x.seed.tolist()} | ' + ' '.join(f'{c} {x[c].mean():.4f} sd {x[c].std(ddof=1) if len(x) > 1 else 0:.4f}' for c in ('acc', 'P', 'R', 'F1', 'AUC')))
    IX = {k: rng.integers(0, len(Y[k]), (B, len(Y[k]))) for k in Y}
    def auc(y, p): r = rankdata(p); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    def two(d): return min(1, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
    res = []
    for a, b, m in (('3', '1', 'acc'), ('3', '1', 'AUC'), ('3', '2', 'acc'), ('4', '3', 'acc'), ('6', '5', 'acc')):
        na, nb = [next(n for n in SYS if n[0] == c) for c in (a, b)]; S = [s for s in SEEDS if (na, s) in Z and (nb, s) in Z]
        if not S: say(f'{a} vs {b}: no common seed'); continue
        D, pt = {}, {}
        for k in Y:
            y = Y[k]; pa, pb = [np.mean([Z[n, s][k] for s in S], 0) for n in (na, nb)]
            if m == 'acc': e = ((pa >= .5) == y).astype(float) - ((pb >= .5) == y); D[k] = e[IX[k]].mean(1); pt[k] = e.mean()
            else: D[k] = np.array([auc(y[i], pa[i]) - auc(y[i], pb[i]) for i in IX[k][:B]]); pt[k] = auc(y, pa) - auc(y, pb)
        sh = D['old'] - D['new']; ci = lambda d: [round(float(v), 4) for v in np.percentile(d, (2.5, 97.5))]
        res.append(dict(cmp=f'{a}-{b}', metric=m, seeds=S, old=pt['old'], old_ci=ci(D['old']), new=pt['new'], new_ci=ci(D['new']), p_new=two(D['new']), shrink=pt['old'] - pt['new'], shrink_ci=ci(sh), p_shrink=two(sh)))
    E = pd.DataFrame(res); o = np.argsort(E.p_new.values); h = np.maximum.accumulate(np.minimum(1, E.p_new.values[o] * (len(E) - np.arange(len(E))))); E.loc[E.index[o], 'p_new_holm'] = h
    E.to_csv(f'{R}/fresh_compare.csv', index=False)
    for r in E.itertuples(): say(f'{r.cmp} {r.metric} seeds {r.seeds} | old {r.old:+.4f} {r.old_ci} | new {r.new:+.4f} {r.new_ci} p {r.p_new:.4f} holm {r.p_new_holm:.4f} | shrink {r.shrink:+.4f} {r.shrink_ci} p {r.p_shrink:.4f}')
    np.savez_compressed(f'{R}/fresh_preds.npz', ids=me.id.values[new].astype(str), y=Y['new'], **{f'{n[0]}_s{s}': q['new'] for (n, s), q in Z.items()})
    open(f'{R}/fresh_summary.txt', 'w').write('\n'.join(OUT)); print('ANALYZE DONE', flush=True)
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]; t = time.time(); {'sample': sample, 'fusion': fusion, 'fusion20': fusion20, 'q3': q3, 'lora': lora, 'qvl': qvl, 'analyze': analyze}[c](*a); print(c, a, f'finished {time.time() - t:.0f}s', flush=True)
