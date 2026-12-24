# FineFake test of the frozen system (PROTOCOL.md, run B). Nothing is trained or tuned on FineFake.
# LLM_MAX_MIN caps the minutes per LLM (the paper used 50 for llm32b); posts are shuffled, so a cap leaves a random subset.
# Run ff_ext.py before analyze. usage: python finefake.py prep (CPU) | fusion | q3 | lora <b32|siglip|clipL> | llm <vl7b|llm14b|llm32b> | analyze (CPU)
import os, sys, re, glob, json, time, shutil, zipfile, pickle, subprocess
os.environ.setdefault('FWS', 'ff'); os.environ.setdefault('HF_HOME', '/tmp/hf')
import numpy as np, pandas as pd
import fresh_fd as X          # shared helpers; its workspace is now $W/ff
W, F, R, norm = X.W, X.F, f'{X.F}/results', X.norm
RAW, SEED, NG = os.environ.get('FF_RAW', '/tmp/finefake'), 20261223, int(os.environ.get('FF_N', 1000))
GROUP = {'snopes': 'ff_snopes', 'snope': 'ff_snopes', 'cdcgov': 'ff_news', 'twitter': 'ff_social', 'reddit': 'ff_social', 'cnn': 'ff_news', 'apnews': 'ff_news', 'cdc': 'ff_news', 'nytimes': 'ff_news', 'washingtonpost': 'ff_news', 'washingtonpos': 'ff_news'}
FFD = ['ff_snopes', 'ff_social', 'ff_news']
class Stub:
    def __init__(s, *a, **k): pass
    def __call__(s, *a, **k): return Stub()
    def __setstate__(s, x): pass
from pandas.compat.pickle_compat import Unpickler as PU      # also maps class locations of older pandas versions
class Safe(PU):       # third-party pickle: only table-building classes may load, everything torch becomes an empty stub
    OK = ('pandas.core.', 'pandas._libs.', 'pandas._typing', 'numpy.core.', 'numpy._core.', 'pandas.arrays')
    def find_class(s, m, n):
        if m.split('.')[0] == 'torch': return Stub
        if (m, n) in (('numpy', 'ndarray'), ('pandas', 'DataFrame'), ('pandas', 'Series'), ('pandas', 'Index'), ('pandas', 'RangeIndex'), ('pandas', 'StringDtype'), ('numpy', 'dtype'), ('collections', 'OrderedDict'), ('builtins', 'slice'), ('builtins', 'list'), ('datetime', 'datetime'), ('datetime', 'date'), ('copyreg', '_reconstructor'), ('builtins', 'object')): return super().find_class(m, n)
        if m.startswith(s.OK) and '.' not in n: return super().find_class(m, n)
        raise pickle.UnpicklingError(f'blocked class {m}.{n}')
def prep():
    from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
    out = f'{F}/data/mediaeval_clean.csv'
    if os.path.exists(out): print('prep cached'); return
    os.makedirs(RAW, exist_ok=True); os.makedirs(f'{F}/img', exist_ok=True); zs = glob.glob(f'{RAW}/*.zip')
    if not zs:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
        subprocess.run(['gdown', '16D9ix7ZOisa4VVBznBTBcv1N7TA-jodH', '-O', f'{RAW}/finefake.zip'], check=True); zs = [f'{RAW}/finefake.zip']
    assert zipfile.is_zipfile(zs[0]), 'download is not a zip: ' + subprocess.run(['file', zs[0]], capture_output=True, text=True).stdout
    for f in ('fakeddit_clean.csv', 'snopes_clean.csv', 'splits.json'): shutil.copy(f'{W}/data/{f}', f'{F}/data/{f}')
    z = zipfile.ZipFile(zs[0]); names = z.namelist(); pk = [n for n in names if n.lower().endswith(('.pkl', '.pickle'))]; print(len(names), 'files in the archive; tables', pk, flush=True)
    parts = []
    for n in pk:
        with z.open(n) as f: d = Safe(f).load()
        if isinstance(d, pd.DataFrame) and {'text', 'image_path', 'label', 'platform'} <= set(d.columns): parts.append(d[[c for c in ('text', 'image_path', 'label', 'fine-grained label', 'platform') if c in d]]); print(n, len(d))
    d = pd.concat(parts, ignore_index=True).drop_duplicates(['text', 'image_path']); log = {'rows': len(d)}; print(d.groupby('platform').label.value_counts().to_string())
    if 'fine-grained label' in d:
        a = ((d.label.astype(int) == 1) == (d['fine-grained label'].astype(int) == 0)).mean(); log['label_check'] = float(a); assert a > .95, f'binary and fine-grained labels disagree ({a:.2f}); check the label direction'
    key = d.platform.astype(str).str.lower().str.replace(r'\.(com|gov|org)$', '', regex=True).str.replace(r'[^a-z]', '', regex=True)
    d['grp'] = key.map(GROUP); print('unmapped platforms', sorted(set(d.platform[d.grp.isna()].astype(str)))); d = d[d.grp.notna()]
    d['label'] = 1 - d.label.astype(int); d['full'] = d.text.fillna('').astype(str).map(lambda s: ' '.join(s.split())); d['text'] = d.full.map(lambda s: ' '.join(s.split()[:60]))
    d['nt'] = d.text.map(norm); d = d[d.nt.str.len() > 0]; log['with text'] = len(d); d = d.drop_duplicates('nt'); log['unique text'] = len(d)
    used = [pd.read_csv(f'{W}/data/{f}', dtype=str) for f in ('fakeddit_clean.csv', 'snopes_clean.csv', 'mediaeval_clean.csv', 'fd20k.csv') if os.path.exists(f'{W}/data/{f}')]
    ttl = {t for u in used for t in u.text.map(norm) if len(t) >= 20}; nt_full = d.full.map(norm)      # titles of 20+ characters contained at the start of the body also count
    hit = d.nt.isin({t for u in used for t in u.text.map(norm)}) | nt_full.map(lambda s: any(s[:k] in ttl for k in range(20, min(len(s), 300) + 1)))
    log['overlap with our posts'] = int(hit.sum()); d = d[~hit]
    byname = {}; [byname.setdefault(os.path.basename(n), []).append(n) for n in names if not n.endswith('/')]
    def member(p):
        c = byname.get(os.path.basename(str(p).replace('\\', '/')), []); q = str(p).replace('\\', '/').lstrip('./'); e = [n for n in c if n.endswith(q)]; return e[0] if e else c[0] if len(c) == 1 else None
    tr = pd.read_csv(f'{W}/data/fakeddit_clean.csv'); H = [h for h in map(X.dhash, tr.image_path) if h is not None]; assert len(H) > .95 * len(tr), 'Fakeddit images missing in /tmp/raw'
    keep, bad, dup = [], 0, 0
    for g in FFD:
        c = d[d.grp == g].sample(frac=1, random_state=SEED); n = 0
        for i, r in c.iterrows():
            if n == NG: break
            m, o = member(r.image_path), f'{F}/img/ff{i}.jpg'
            try:
                with z.open(m) as f: im = Image.open(f).convert('RGB')
                assert min(im.size) >= 32; im.thumbnail((512, 512)); im.save(o, quality=90)
            except Exception: bad += 1; continue
            if X.near(X.dhash(o), H): dup += 1; os.remove(o); continue
            keep.append(dict(id=f'ff{i}', text=r.text, label=r.label, image_path=o, en=1, src='', grp=g, platform=r.platform, words=len(r.full.split()))); n += 1
        print(g, n, flush=True)
    k = tr[tr.id.astype(str).isin({str(i) for i in json.load(open(f'{W}/data/splits.json'))['test']})].sample(X.NCHK, random_state=SEED).copy()
    k['src'] = k.id; k['id'] = 'chk_' + k.id.astype(str); k['en'] = 0; k['grp'] = 'chk'; a = pd.DataFrame(keep)
    a = pd.concat([a, k[['id', 'text', 'label', 'image_path', 'en', 'src', 'grp']]]); a['event'] = a.id; a['image_id'] = a.id; a.to_csv(out, index=False)
    log.update(unreadable_image=bad, near_duplicate_image=dup, groups={g: [int((a.grp == g).sum()), float(a[a.grp == g].label.mean())] for g in FFD}); json.dump(log, open(f'{R}/prep_log.json', 'w'), indent=1); print(log, 'PREP DONE', flush=True)
def fusion():
    X.fusion((("SETS = {", "SETS = {'imgonly': [('clip_b32', ['v']), ('siglip_so400m', ['v'])], 'textonly': [('clip_b32', ['t']), ('siglip_so400m', ['t'])], "),
              ("[('concat', 'mlp'), ('concat', 'linear'), ('all', 'mlp')]", "[('all', 'mlp'), ('imgonly', 'mlp'), ('textonly', 'mlp')]")))
def lora(a): X.LORA = {'b32': ['b32me_lora'], 'siglip': ['siglipme_lora'], 'clipL': ['clipLme_lora']}; X.lora(a)
def llm(which):
    import torch; from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    src = open(f'{X.HERE}/llm_me.py').read(); ns = {}; exec(src[src.index('POST = ('):src.index('VLP = {')], ns)      # the published prompts, copied from the original script
    tag, prompt = {'vl7b': ('qwen7b_{}_claim_text', ns['CLAIM']), 'llm14b': ('llm14b_{}_fact', ns['TFACT']), 'llm32b': ('llm32b_{}_fact', ns['TFACT'])}[which]
    me = pd.read_csv(f'{F}/data/mediaeval_clean.csv', dtype={'id': str}); out = f'{R}/{tag.format("me")}.csv'; done = pd.read_csv(out, dtype={'id': str}) if os.path.exists(out) else pd.DataFrame({'id': [], 'p_fake': []})
    # 24 Snopes posts with stored scores are rescored first: checks batching and quantisation before any FineFake post is scored
    sn = pd.read_csv(f'{W}/data/snopes_clean.csv', dtype={'id': str}); st = pd.read_csv(f'{W}/results/{tag.format("snopes")}.csv', dtype={'id': str}).set_index('id').p_fake; ck = sn[sn.id.isin(st.index)].head(24)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
    if which == 'vl7b':
        from transformers import Qwen2_5_VLForConditionalGeneration as C, AutoProcessor
        mid = 'Qwen/Qwen2.5-VL-7B-Instruct'; m = C.from_pretrained(mid, device_map={'': 0}, quantization_config=bnb, low_cpu_mem_usage=True).eval(); T = AutoProcessor.from_pretrained(mid); tok = T.tokenizer
        chat = lambda t: T.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': t}]}], tokenize=False, add_generation_prompt=True)
    else:
        mid = {'llm14b': 'Qwen/Qwen2.5-14B-Instruct', 'llm32b': 'unsloth/Qwen2.5-32B-Instruct-bnb-4bit'}[which]
        kw = dict(device_map={'': 0}, quantization_config=bnb) if which == 'llm14b' else dict(device_map='auto', max_memory={0: '14GiB', 1: '14GiB'}, torch_dtype=torch.float16)
        m = AutoModelForCausalLM.from_pretrained(mid, low_cpu_mem_usage=True, **kw).eval(); tok = AutoTokenizer.from_pretrained(mid)
        chat = lambda t: tok.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True)
    tok.padding_side = 'left'; YN = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', 'No')]; dev = m.get_input_embeddings().weight.device
    @torch.no_grad()
    def score(ts):
        e = tok([chat(prompt.format(t=t)) for t in ts], return_tensors='pt', padding=True, add_special_tokens=False).to(dev); z = m(**e, logits_to_keep=1).logits[:, -1].float()[:, YN]
        return np.nan_to_num(1 - torch.softmax(z, 1)[:, 0].cpu().numpy(), nan=.5)
    # Dec 24 diagnosis of the llm14b failure: the check is run with batches of 8 (left padding) and of 1 (as the published scores were made)
    ref = st[ck.id].values; R_ = {}
    for bs in (8, 1):
        try:
            c = np.concatenate([score(list(ck.text[i:i + bs])) for i in range(0, 24, bs)]); r = np.corrcoef(pd.Series(c).rank(), pd.Series(ref).rank())[0, 1]
            R_[bs] = (r, float(np.abs(c - ref).mean())); print(which, f'check bs{bs}: rank corr {r:.3f} mean abs diff {np.abs(c - ref).mean():.3f} n_half {(np.abs(c - .5) < 1e-6).sum()}', flush=True)
        except Exception as e: print(which, f'check bs{bs} ERROR {type(e).__name__}: {str(e)[:300]}', flush=True); torch.cuda.empty_cache()
    BS = next((b for b in (8, 1) if b in R_ and (R_[b][0] > .9 or R_[b][1] < .02)), None)   # saturated scores tie, so rank corr alone is not a fair check (14B: mean abs diff .000 but rank corr .65)
    assert BS, f'scores do not reproduce the published ones {R_}'; print(which, 'using batch size', BS, flush=True)
    td = me[~me.id.isin(done.id) & (me.en == 1)].sample(frac=1, random_state=0); t0 = time.time(); CAP = float(os.environ.get('LLM_MAX_MIN', 1e9)) * 60   # shuffled, so a time cap leaves a random subset
    for i in range(0, len(td), BS):
        b = td.iloc[i:i + BS]; done = pd.concat([done, pd.DataFrame({'id': b.id.values, 'p_fake': score(list(b.text))})], ignore_index=True)
        if i % 160 == 0 or i + BS >= len(td): done.to_csv(out, index=False); print(which, i, len(td), f'{time.time() - t0:.0f}s', flush=True)
        if time.time() - t0 > CAP: done.to_csv(out, index=False); print(which, 'TIME CAP reached', len(done), 'posts scored', flush=True); break
    print(which, 'LLM DONE', flush=True)
def analyze():
    os.environ['PAT'] = 'fusionme_all_mlp,siglipme_lora,clipLme_lora,b32me_lora,ext_imgonly,ext_textonly'; import triage as T; from sklearn.metrics import roc_auc_score; from scipy.stats import rankdata
    B = int(os.environ.get('B', 10000)); OUT = []; say = lambda s: (print(s, flush=True), OUT.append(s))
    me = pd.read_csv(f'{F}/data/mediaeval_clean.csv', dtype={'id': str, 'src': str}); ALT = {}      # image-only / text-only scores come from ff_ext.py
    ffp = lambda pre, t, s: np.load(f'{R}/{pre}{ALT.get(t, t)}_s{s}.npy'); TE = [str(i) for i in T.SPL['test']]; pos = {i: k for k, i in enumerate(TE)}; ck = me.en.values == 0; ci = np.array([pos[i] for i in me.src[ck]]); bad = False
    NSEED = {}
    for t in T.COMPS:
        NSEED[t] = [s for s in T.COMPS[t] if os.path.exists(f'{R}/probs_me_{ALT.get(t, t)}_s{s}.npy')]; assert NSEED[t], f'no FineFake scores for {t}'
        for s in NSEED[t]: d = np.abs(ffp('probs_me_', t, s)[ck] - np.load(T.fpath('probs_', t, s))[ci]).mean(); bad |= d > .02; say(f'check {t} s{s} mean abs diff {d:.4f}' + (' BROKEN' if d > .02 else ''))
    if bad: say('STOP: rescoring does not reproduce stored scores; FineFake results not computed'); open(f'{R}/ff_summary.txt', 'w').write('\n'.join(OUT)); return
    T.COMPS.update(NSEED); G = [g for g in FFD if (me.grp == g).any()]; IX = {g: np.where(me.grp == g)[0] for g in G}; rd = lambda f: pd.read_csv(f'{R}/{f}.csv', dtype={'id': str}).set_index('id').p_fake.reindex(me.id).fillna(.5).values
    q3 = rd('qwen_me_claim_true'); KN = [rd(t.format('me')) for t, _ in T.KNOW_MEMBERS]; SRC = list(T.DOMS); base0, emb0, zz = T.base_prob, T.emb, None
    for g in G: T.IDS[g] = list(me.id[IX[g]]); T.Y[g] = me.label.values[IX[g]]; T.DN[g] = g; T.txt.update(dict(zip(T.IDS[g], me.text[IX[g]])))
    T.base_prob = lambda t, s, d, ids: T.clipp(ffp('probs_me_', t, s if s in T.COMPS[t] else T.COMPS[t][s % len(T.COMPS[t])])[IX[d]]) if d in IX else base0(t, s, d, ids)
    def emb(p):
        e = emb0(p)
        if p == 'me_' and e is not None: f0, T.FEAT = T.FEAT, f'{F}/features'; e.update(emb0('me_')); T.FEAT = f0
        return e
    T.emb = emb; T.DOMS = SRC + G; ood = T.ood_scores(); assert ood, 'embeddings missing'; K, DK = {}, {}
    for d in SRC: K[d], u, _ = T.knowledge(d, False); assert len(u) == 3, f'{d}: knowledge members {u}'; Z = [T.logit([T.ldq(t.format(T.LLMNAME[d])).get(i, .5) for i in T.IDS[d]], 1e-15) for t, _ in T.KNOW_MEMBERS]; DK[d] = T.sig(np.clip(np.array(Z), -15, 15)).std(0)
    for g in G: Z = np.array([T.logit(k[IX[g]], 1e-15) for k in KN]); K[g] = T.sig(Z.mean(0)); DK[g] = T.sig(np.clip(Z, -15, 15)).std(0)
    Q = {**{d: np.array([T.Q3.get(i, .5) for i in T.IDS[d]]) for d in SRC}, **{g: q3[IX[g]] for g in G}}; bc = dict(pat='dagate', know='k0', feats=T.RFEATS_ALL, prior=False, calsrc='all')
    MODES = {'pattern only': 'pat', 'knowledge only': 'know', 'plain average': 'avg', 'TRIAGE-U': 'relgate', 'TRIAGE learned': 'soft'}; P = {(m, g): [] for m in MODES for g in G}; rel = []
    for s in T.SEEDS:
        pe, dis, _, _ = T.pattern_expert(s); V = {d: T.sml_rel([pe['dagate'][d], K[d], Q[d]]) for d in T.DOMS}
        D = {d: dict(y=T.Y[d], v=V[d], dagate=pe['dagate'][d], k0=K[d], R=T.rfeats(d, pe['dagate'][d], K[d], dis[d], ood, DK[d], V[d][0] - V[d][1])) for d in T.DOMS}
        for g in G:
            rel.append(dict(group=g, seed=s, v_pattern=V[g][0], v_know=V[g][1], v_qwen=V[g][2], share_pattern=V[g][0] ** 2 / max(V[g][0] ** 2 + V[g][1] ** 2, 1e-9), degenerate=bool(V[g][0] == 0 and V[g][1] == 0)))
            for m, mo in MODES.items(): P[m, g].append(T.route(dict(bc, mode=mo), D, [(d, np.arange(len(T.Y[d]))) for d in SRC], (g, np.arange(len(T.Y[g]))), s)[0])
    pd.DataFrame(rel).to_csv(f'{R}/ff_router.csv', index=False); [say(' '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in r.items())) for r in rel]
    rows = [dict(system=m, group=g, seed=T.SEEDS[i], n=len(T.Y[g]), fake=T.Y[g].mean(), **T.met(T.Y[g], p)) for (m, g), L in P.items() for i, p in enumerate(L)]; M = pd.DataFrame(rows); M.to_csv(f'{R}/ff_metrics.csv', index=False)
    for (g, m), x in M.groupby(['group', 'system'], sort=False): say(f'{g} n{x.n.iloc[0]} fake {x.fake.iloc[0]:.3f} | {m} | ' + ' '.join(f'{c} {x[c].mean():.3f}' for c in ('acc', 'P', 'R', 'F1', 'AUC', 'ECE')))
    rng = np.random.default_rng(0); res = []
    def auc(y, r): n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    for g in G:
        y = T.Y[g]; E = {m: np.mean(P[m, g], 0) for m in MODES}; A = {m: auc(y, rankdata(p)) for m, p in E.items()}; I = rng.integers(0, len(y), (B, len(y))); I = [i for i in I if 0 < y[i].sum() < len(y)]
        BS = {m: np.array([auc(y[i], rankdata(p[i])) for i in I]) for m, p in E.items()}; best = max(('pattern only', 'knowledge only'), key=A.get)
        for k, a, b in (('primary', 'TRIAGE-U', 'plain average'), ('secondary', 'TRIAGE-U', best), ('secondary', 'knowledge only', 'pattern only'), ('secondary', 'TRIAGE learned', 'plain average')):
            d = BS[a] - BS[b]; res.append(dict(kind=k, group=g, a=a, b=b, d_auc=A[a] - A[b], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=min(1, 2 * min(((d <= 0).sum() + 1), ((d >= 0).sum() + 1)) / (len(d) + 1)), descriptive=bool(min(y.sum(), len(y) - y.sum()) < 100)))
    C = pd.DataFrame(res)
    for k in ('primary', 'secondary'):
        ix = C.index[C.kind == k]; o = C.loc[ix].p.sort_values().index; C.loc[o, 'p_holm'] = np.maximum.accumulate(np.minimum(1, C.loc[o].p.values * np.arange(len(o), 0, -1)))
    C.to_csv(f'{R}/ff_compare.csv', index=False); [say(f'{r.kind} {r.group} {r.a} minus {r.b} {r.d_auc:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] p {r.p:.4f} holm {r.p_holm:.4f}' + (' DESCRIPTIVE' if r.descriptive else '')) for r in C.itertuples()]
    np.savez_compressed(f'{R}/ff_preds.npz', **{f'{m}|{g}': np.array(L) for (m, g), L in P.items()}, **{f'y|{g}': T.Y[g] for g in G}, **{f'ids|{g}': np.array(T.IDS[g], dtype=str) for g in G})
    open(f'{R}/ff_summary.txt', 'w').write('\n'.join(OUT)); print('ANALYZE DONE', flush=True)
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]; t = time.time(); {'prep': prep, 'fusion': fusion, 'q3': X.q3, 'lora': lora, 'llm': llm, 'analyze': analyze}[c](*a); print(c, a, f'finished {time.time() - t:.0f}s', flush=True)
