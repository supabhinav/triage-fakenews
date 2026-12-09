# Turn raw retrieval into evidence sets per condition, with leakage filters, and report leakage diagnostics.
# Conditions (top-K passages each, chosen by a cross-encoder reranker against the claim):
#   wiki      : Wikipedia passages, BM25 over the 2018-12-20 DPR snapshot (fixed date; leak-free for claims after it)
#   web_raw   : all web snippets (LEAK UPPER BOUND: includes fact-check sites)
#   web_dom   : drop fact-check / dataset / academic domains and fact-check URL paths
#   web_clean : web_dom + drop snippets containing verdict words (false, hoax, debunk, ...)
#   cap_clean : caption-based web search (image proxy), same filters as web_clean
#   all_clean : wiki (verdict-word passages dropped) + web_clean + cap_clean pooled, top-K
# usage: python ev_build.py snopes me fd
import os, sys, re, json
from urllib.parse import urlparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'; RES = f'{W}/results'; os.makedirs(RES, exist_ok=True)
K = int(os.environ.get('EV_K', 4))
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
def chunks(text, n=90, step=70):
    out = []
    for para in text.split('\n\n'):
        w = para.split()
        if len(w) < 12: continue
        for s in range(0, max(1, len(w) - n + step), step): out.append(' '.join(w[s:s + n]))
    return out
tokre = re.compile(r'[a-z0-9]+'); STOP = set('the a an of and or to in on for is are was were be by with at from this that it as rt'.split())
def toks(s): return {t for t in tokre.findall(s.lower()) if t not in STOP and len(t) > 2}
def overlap_top(q, cands, n):
    qt = toks(q)
    if not cands: return []
    sc = [len(qt & toks(c)) / (1 + len(toks(c)) ** 0.3) for c in cands]
    return [cands[i] for i in np.argsort(sc)[::-1][:n]]
from sentence_transformers import CrossEncoder
import torch
ce = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cuda' if torch.cuda.is_available() else 'cpu', max_length=256)
def rerank(q, cands, k=K):
    cands = [c for c in dict.fromkeys(cands) if c]
    if not cands: return []
    s = ce.predict([(q, c) for c in cands], batch_size=64, show_progress_bar=False)
    return [cands[i] for i in np.argsort(s)[::-1][:k]]
def snip(r): return re.sub(r'\s+', ' ', f"{r.get('title','')}: {r.get('body','')}").strip()[:600]
diag = []
for DS in sys.argv[1:]:
    cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str}); lab = dict(zip(cl.id, cl.label))
    import glob as _g
    recs = {}
    for fn in sorted(_g.glob(f'{EV}/{DS}_*_raw_*.jsonl')):  # merge wiki / web / cap shards by id
        for l in open(fn):
            try: x = json.loads(l)
            except Exception: continue
            recs.setdefault(x['id'], {'id': x['id'], 'query': x['query'], 'wiki': [], 'web': [], 'capweb': []}).update({k: v for k, v in x.items() if v})
    recs = {i: r for i, r in recs.items() if i in lab}  # e.g. Fakeddit: wiki was run on 1,000, web on the first 500
    print(DS, 'claims', len(cl), 'retrieved', len(recs), flush=True)
    sets = {c: {} for c in ['wiki', 'web_raw', 'web_dom', 'web_clean', 'cap_clean', 'all_clean']}
    st = []
    for i, r in recs.items():
        q = r['query']; wk = [f"[Wikipedia (2018-12 snapshot): {p['title']}] {p['text']}" for p in r['wiki']]
        web = r.get('web') or []; cap = r.get('capweb') or []
        fl = [dom_flag(x['url']) for x in web]
        raw = [snip(x) for x in web]
        dom = [snip(x) for x, (fc, da) in zip(web, fl) if not fc and not da]
        cln = [s for s in dom if not VERDICT.search(s)]
        capc = [snip(x) for x in cap if not any(dom_flag(x['url'])) and not VERDICT.search(snip(x))]
        sets['wiki'][i] = rerank(q, wk); sets['web_raw'][i] = rerank(q, raw); sets['web_dom'][i] = rerank(q, dom)
        sets['web_clean'][i] = rerank(q, cln)
        qc = r.get('caption') or q
        sets['cap_clean'][i] = rerank(qc, capc)
        sets['all_clean'][i] = rerank(q, [w for w in sets['wiki'][i] if not VERDICT.search(w)] + sets['web_clean'][i] + sets['cap_clean'][i])
        st.append({'id': i, 'label': lab.get(i), 'n_wiki_pages': len(r['wiki']), 'n_web': len(web), 'n_fc_dom': sum(f for f, _ in fl),
                   'n_data_dom': sum(d for _, d in fl), 'n_verdict_raw': sum(bool(VERDICT.search(s)) for s in raw),
                   'n_web_clean': len(cln), 'n_verdict_wiki': sum(bool(VERDICT.search(w)) for w in wk), 'n_cap_clean': len(capc), 'snopes_hit': any('snopes.com' in (x['url'] or '') for x in web)})
    for c, d in sets.items(): json.dump(d, open(f'{EV}/{DS}_ev_{c}.json', 'w'))
    st = pd.DataFrame(st); st.to_csv(f'{EV}/{DS}_leak_stats.csv', index=False)
    y = st.label.values
    def auc(v):
        try: return round(roc_auc_score(y, v), 3)
        except Exception: return None
    dg = {'dataset': DS, 'n': len(st), 'has_wiki': round((st.n_wiki_pages > 0).mean(), 3), 'mean_web': round(st.n_web.mean(), 2),
          'claims_with_factcheck_hit': round((st.n_fc_dom > 0).mean(), 3), 'claims_with_snopes_hit': round(st.snopes_hit.mean(), 3),
          'claims_with_dataset_hit': round((st.n_data_dom > 0).mean(), 3), 'mean_verdict_snippets_raw': round(st.n_verdict_raw.mean(), 2),
          'has_clean_web': round((st.n_web_clean > 0).mean(), 3),
          # leakage probes: AUC of trivially counting fact-check hits / verdict words in the RAW evidence (no model)
          'leak_auc_factcheck_count': auc(st.n_fc_dom), 'leak_auc_verdict_count': auc(st.n_verdict_raw)}
    print(dg, flush=True); diag.append(dg)
pd.DataFrame(diag).to_csv(f'{RES}/evleak_diag_{"_".join(sys.argv[1:])}.csv', index=False)
print('BUILD DONE')
