# Evidence retrieval. (1) Wikipedia: BM25 over the DPR Wikipedia snapshot (dump of 2018-12-20, 21M 100-word passages;
# pyserini prebuilt index 'wikipedia-dpr'), queried locally -> no API rate limits, fixed snapshot date (claims dated after it
# cannot leak through Wikipedia). The live Wikipedia API was tried first but Kaggle's shared IPs get HTTP 429 (500 req/h/IP).
# (2) Web search (ddgs metasearch: duckduckgo/brave/mojeek) on the claim text; (3) web search on an image caption.
# Raw web results are kept with leakage flags; filtering happens in ev_build.py.
# usage: python ev_retrieve.py snopes|me|fd [shard nshards]   (resumable)
import os, sys, re, json, time, random, subprocess
W = os.environ.get('FND_WORK', 'work'); DATA = f'{W}/data'; EV = f'{DATA}/evidence'; os.makedirs(EV, exist_ok=True)
import pandas as pd
DS = sys.argv[1]; SH, NSH = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
MODE = os.environ.get('EV_MODE', 'all')  # all | wiki | web | cap
claims = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str}).iloc[SH::NSH]; claims['query'] = claims['query'].fillna('').astype(str)
out = f'{EV}/{DS}_{MODE}_raw_{SH}.jsonl'
done = set()
import glob as _g
for _f in _g.glob(f'{EV}/{DS}_{MODE}_raw_*.jsonl'):  # all shard files, so re-sharding never repeats a query
    for l in open(_f):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
searcher = None
if MODE in ('all', 'wiki'):
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr')
def wiki(q, n=20):
    q = re.sub(r'[^\w\s\'-]', ' ', q)[:300]
    try: hits = searcher.search(q, k=n)
    except Exception as e: print('  wiki err', e, flush=True); return []
    res = []
    for h in hits:
        try:
            raw = json.loads(searcher.doc(h.docid).raw())['contents']
            title, _, text = raw.partition('\n')
            res.append({'docid': h.docid, 'title': title.strip('"'), 'text': text.strip(), 'score': round(h.score, 3)})
        except Exception: pass
    return res
BACKENDS = ['auto']  # single engines return nothing from Kaggle IPs; ddgs 'auto' works
_d = None
def web(query, n=8):
    global _d
    if not query: return []
    for k in range(6):
        be = BACKENDS[k % len(BACKENDS)]
        try:
            if _d is None:
                from ddgs import DDGS; _d = DDGS(timeout=20)
            res = _d.text(query[:300], max_results=n, region='us-en', safesearch='off', backend=be) or []
            time.sleep(random.uniform(1.0, 2.0))
            if res: return [{'url': r.get('href', ''), 'title': r.get('title', ''), 'body': r.get('body', ''), 'engine': be} for r in res]
        except Exception as e:
            msg = str(e)[:100]; _d = None
            if k >= 3: print('  web retry', k, be, msg, flush=True)
            time.sleep(3 * (k + 1))
    return []
t0 = time.time(); todo = claims[~claims.id.isin(done)]
print(DS, MODE, 'shard', SH, NSH, 'claims', len(claims), 'todo', len(todo), flush=True)
with open(out, 'a') as f:
    for k, r in enumerate(todo.itertuples()):
        rec = {'id': r.id, 'query': r.query}
        if MODE in ('all', 'wiki'): rec['wiki'] = wiki(r.query)
        if MODE in ('all', 'web'): rec['web'] = web(r.query)
        if MODE == 'cap':
            cap = r.caption if isinstance(r.caption, str) else ''
            rec['caption'] = cap; rec['capweb'] = web(cap)
        f.write(json.dumps(rec) + '\n'); f.flush()
        if k % 50 == 0: print(f'  {DS} {MODE} {k}/{len(todo)} {time.time()-t0:.0f}s wiki={len(rec.get("wiki", []))} web={len(rec.get("web", rec.get("capweb", [])))}', flush=True)
print(DS, MODE, 'RETRIEVE DONE', time.time() - t0, flush=True)
