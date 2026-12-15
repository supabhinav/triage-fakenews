# Build reverse-image evidence sets with the same leak filters as ev_build.py (domain list + verdict words, lists copied
# verbatim), plus a SOURCE-POST filter: pages that are the post itself (tweet id / reddit id in the URL, or a twitter/reddit
# page whose title near-duplicates the post text). Writes data/evidence/{DS}_ev_{cond}.json for ev_llm.py and leak stats.
#   revimg_raw : every page/snippet the engine returned (LEAK UPPER BOUND)
#   revimg     : minus fact-check / dataset domains, source-post pages and verdict-word snippets (+ clean best-guess label)
#   allrev     : all_clean (wiki + web_clean + cap_clean, existing) + revimg pooled, reranked top-K
# usage: python rev_build.py ENGINES DS1 DS2 ...    e.g. python rev_build.py bing,yandex snopes me fd
import os, sys, re, json
from urllib.parse import urlparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'; RES = f'{W}/results'; os.makedirs(RES, exist_ok=True)
K = int(os.environ.get('EV_K', 4))
ENGS = sys.argv[1].split(',')
FC_DOM = ['snopes.com', 'politifact.com', 'factcheck.org', 'fullfact.org', 'leadstories.com', 'checkyourfact.com', 'truthorfiction.com',
          'hoax-slayer', 'hoaxslayer', 'factcheck.afp.com', 'healthfeedback.org', 'sciencefeedback.co', 'climatefeedback.org', 'mediabiasfactcheck.com',
          'boomlive.in', 'altnews.in', 'factly.in', 'vishvasnews.com', 'thequint.com/news/webqoof', 'logically', 'misbar.com', 'africacheck.org',
          'verafiles.org', 'polygraph.info', 'metabunk.org', 'hoaxeye', 'urbanlegends.about.com', 'thoughtco.com', 'factcheckni', 'newschecker',
          'teyit.org', 'maldita.es', 'newtral.es', 'correctiv.org', 'dpa-factchecking', 'factuel.afp.com', 'usatoday.com/story/news/factcheck',
          'washingtonpost.com/politics/fact-checker', 'reuters.com/fact-check', 'reuters.com/article/factcheck', 'apnews.com/article/fact-check',
          'apnews.com/hub/ap-fact-check', 'factcheck', 'fact-check', 'fact_check', 'hoax', 'debunk', 'rumor', 'rumour', 'myth', 'fake-news', 'fakenews']
# the evaluation datasets themselves can be on the web (papers, repos): never allowed as evidence
DATA_DOM = ['github.com', 'githubusercontent.com', 'arxiv.org', 'researchgate.net', 'aclanthology.org', 'semanticscholar.org', 'kaggle.com',
            'huggingface.co', 'paperswithcode.com', 'ieeexplore', 'springer.com', 'sciencedirect.com', 'mdpi.com', 'plos.org', 'acm.org',
            'mediaeval', 'figshare.com', 'zenodo.org', 'scholar.google', 'dl.acm.org', 'openreview.net', 'ncbi.nlm.nih.gov/pmc']
VERDICT = re.compile(r"\b(false|falsely|fake|faked|hoax\w*|debunk\w*|myth\w*|misleading|mislead\w*|fact[- ]?check\w*|fabricat\w*|doctored|photoshop\w*|"
                     r"satir\w*|rumou?r\w*|not true|untrue|no evidence|misinformation|disinformation|conspiracy|bogus|manipulated|altered|"
                     r"miscaption\w*|misattribut\w*|unproven|urban legend|scam|baseless|debunked|viral (claim|image|photo|post)|claims? that)\b", re.I)
def dom_flag(u):
    u = (u or '').lower(); h = urlparse(u).netloc + urlparse(u).path
    return any(d in h for d in FC_DOM), any(d in h for d in DATA_DOM)
tokre = re.compile(r'[a-z0-9]+'); STOP = set('the a an of and or to in on for is are was were be by with at from this that it as rt'.split())
def toks(s): return {t for t in tokre.findall((s or '').lower()) if t not in STOP and len(t) > 2}
def jac(a, b):
    a, b = toks(a), toks(b); return len(a & b) / max(1, len(a | b))
SOCIAL = ('twitter.com', 'x.com', 'reddit.com', 'redd.it', 'imgur.com', 't.co', 'facebook.com', 'instagram.com')
def source_post(it, pid, text):
    u = (it.get('url') or '').lower(); raw = pid[2:] if pid[:2] in ('me', 'sn') else pid
    if raw and len(raw) >= 5 and raw.lower() in u: return True                     # tweet id / reddit id in the URL
    host = urlparse(u).netloc
    if any(s in host for s in SOCIAL) and jac(it.get('title', '') + ' ' + it.get('body', ''), text) >= 0.5: return True
    return False
from sentence_transformers import CrossEncoder
ce = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu', max_length=256)
def rerank(q, cands, k=K):
    cands = [c for c in dict.fromkeys(cands) if c]
    if not cands: return []
    s = ce.predict([(q, c) for c in cands], batch_size=64, show_progress_bar=False)
    return [cands[i] for i in np.argsort(s)[::-1][:k]]
def snip(it):
    d = urlparse(it.get('url') or '').netloc.replace('www.', '') or 'n/a'
    return re.sub(r'\s+', ' ', f"[Reverse image search, page with this image ({d})] {it.get('title','')}: {it.get('body','')}").strip(' :')[:600]
diag = []
for DS in sys.argv[2:]:
    cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str})
    txt = {'snopes': 'snopes_clean', 'me': 'mediaeval_clean', 'fd': 'fakeddit_clean'}[DS]
    T = dict(pd.read_csv(f'{W}/data/{txt}.csv', dtype={'id': str})[['id', 'text']].values)
    R = {}
    for E in ENGS:
        fn = f'{EV}/{DS}_rev{E}_raw.jsonl'
        if not os.path.exists(fn): continue
        for l in open(fn):
            try: x = json.loads(l)
            except Exception: continue
            if x.get('ok'): R.setdefault(x['image_path'], {})[E] = x
    allc = json.load(open(f'{EV}/{DS}_ev_all_clean.json'))
    sets = {c: {} for c in ['revimg_raw', 'revimg', 'allrev']}; st = []
    for r in cl.itertuples():
        q = r.query if isinstance(r.query, str) else ''; text = T.get(r.id, q)
        recs = R.get(r.image_path, {})
        items = [dict(it, engine=E) for E, x in recs.items() for it in (x.get('items') or []) if (it.get('title') or it.get('body'))]
        guesses = [x.get('best_guess') for x in recs.values() if x.get('best_guess')]
        fl = [dom_flag(it.get('url')) for it in items]; sp = [source_post(it, r.id, text) for it in items]
        raw = [snip(it) for it in items] + [f'[Reverse image search best guess] {g}' for g in guesses]
        keep = [it for it, (fc, da), s in zip(items, fl, sp) if not fc and not da and not s]
        cln = [snip(it) for it in keep if not VERDICT.search(snip(it))]
        cln += [f'[Reverse image search best guess] {g}' for g in guesses if not VERDICT.search(g)]
        sets['revimg_raw'][r.id] = rerank(q, raw); sets['revimg'][r.id] = rerank(q, cln)
        sets['allrev'][r.id] = rerank(q, list(allc.get(r.id, [])) + sets['revimg'][r.id])
        st.append({'id': r.id, 'label': r.label, 'searched': bool(recs), 'n_items': len(items),
                   'n_pages': sum(it.get('kind') in ('pages_including', 'sites', 'exact') for it in items),
                   'n_fc_dom': sum(f for f, _ in fl), 'n_data_dom': sum(d for _, d in fl), 'n_source_post': sum(sp),
                   'snopes_hit': any('snopes.com' in (it.get('url') or '') for it in items),
                   'n_verdict_raw': sum(bool(VERDICT.search(s)) for s in raw), 'n_clean': len(cln)})
    for c, d in sets.items(): json.dump(d, open(f'{EV}/{DS}_ev_{c}.json', 'w'))
    st = pd.DataFrame(st); st.to_csv(f'{EV}/{DS}_revleak_stats.csv', index=False); y = st.label.values
    def auc(v):
        try: return round(roc_auc_score(y, v), 3)
        except Exception: return None
    dg = {'dataset': DS, 'engines': '+'.join(ENGS), 'n': len(st), 'searched': round(st.searched.mean(), 3), 'has_any_result': round((st.n_items > 0).mean(), 3),
          'mean_items': round(st.n_items.mean(), 2), 'claims_with_factcheck_hit': round((st.n_fc_dom > 0).mean(), 3),
          'claims_with_snopes_hit': round(st.snopes_hit.mean(), 3), 'claims_with_source_post_hit': round((st.n_source_post > 0).mean(), 3),
          'claims_with_dataset_hit': round((st.n_data_dom > 0).mean(), 3), 'mean_verdict_snippets_raw': round(st.n_verdict_raw.mean(), 2),
          'has_clean_rev': round((st.n_clean > 0).mean(), 3), 'leak_auc_factcheck_count': auc(st.n_fc_dom), 'leak_auc_verdict_count': auc(st.n_verdict_raw),
          'leak_auc_source_post': auc(st.n_source_post), 'auc_n_pages': auc(st.n_pages)}
    print('REVB>', json.dumps(dg).replace('"', ''), flush=True); diag.append(dg)
pd.DataFrame(diag).to_csv(f'{RES}/revleak_diag.csv', index=False)
print('REV BUILD DONE')
