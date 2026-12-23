# CPU/network job for the remaining limitation checks (runs in parallel with the GPU chain).
# (1) Memorisation set: scrape Snopes fact-checks (ClaimReview JSON-LD): OLD = published 2020-2022 (before every model's cutoff),
#     NEW = published >= 2025-01-01 (after every model's cutoff). Same source, same label mapping as the Snopes set.
# (2) Evidence: ddgs web text with fact-check domains removed ("clean") for NEW, OLD, MediaEval (all posts) and 1000 Fakeddit test posts;
#     time-filtered evidence for NEW = ddgs news items dated before the fact-check's publication date (fact-check domains removed).
import os, re, json, time, random, subprocess, sys
import pandas as pd, numpy as np
try: from ddgs import DDGS
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ddgs'], check=False); from ddgs import DDGS
import requests
W = os.environ.get('FND_WORK', 'work'); D = f'{W}/data'; E = f'{W}/data/ev2'; os.makedirs(E, exist_ok=True)
def log(s): print(time.strftime('%H:%M:%S'), s, flush=True)
REAL = {'True', 'Mostly True', 'Correct Attribution'}
FAKE = {'False', 'Mostly False', 'Miscaptioned', 'Misattributed', 'Labeled Satire', 'Originated as Satire', 'Legend', 'Fake', 'Scam'}
FC_DOM = ['snopes.com', 'politifact.com', 'factcheck.org', 'fullfact.org', 'leadstories.com', 'checkyourfact.com', 'truthorfiction.com',
          'hoax-slayer', 'hoaxslayer', 'factcheck.afp.com', 'healthfeedback.org', 'sciencefeedback.co', 'climatefeedback.org', 'mediabiasfactcheck.com',
          'verafiles.org', 'polygraph.info', 'metabunk.org', 'newschecker', 'maldita.es', 'newtral.es', 'correctiv.org', 'factuel.afp.com',
          'usatoday.com/story/news/factcheck', 'washingtonpost.com/politics/fact-checker', 'reuters.com/fact-check', 'apnews.com/article/fact-check',
          'factcheck', 'fact-check', 'fact_check', 'hoax', 'debunk', 'rumor', 'rumour', 'fake-news', 'fakenews']
def is_fc(u): u = (u or '').lower(); return any(d in u for d in FC_DOM)
H = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36'}
def get(u):
    for k in range(3):
        try:
            r = requests.get(u, headers=H, timeout=20)
            if r.status_code == 200: return r.text
            if r.status_code in (403, 429): time.sleep(5 * (k + 1))
        except Exception: time.sleep(3)
    return ''
def claimreview(html):
    for m in re.finditer(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try: j = json.loads(m.group(1))
        except Exception: continue
        items = j if isinstance(j, list) else j.get('@graph', [j]) if isinstance(j, dict) else []
        for it in items:
            if isinstance(it, dict) and it.get('@type') in ('ClaimReview', ['ClaimReview']):
                rr = it.get('reviewRating') or {}
                return it.get('claimReviewed'), (rr.get('alternateName') or '').strip(), (it.get('datePublished') or '')[:10]
    return None, None, None
SF = f'{D}/snopes_time.csv'
if not os.path.exists(SF):
    rows, seen = [], set(); want = {'new': 300, 'old': 300}; cnt = {'new': 0, 'old': 0}
    pages = list(range(1, 120)) + list(range(250, 900, 4))
    for pn in pages:
        if all(cnt[b] >= want[b] for b in want): break
        lst = get(f'https://www.snopes.com/fact-check/?pagenum={pn}')
        links = list(dict.fromkeys(re.findall(r'https://www\.snopes\.com/fact-check/[a-z0-9\-]+/', lst)))
        if not links: log(f'page {pn}: no links ({len(lst)} bytes)'); continue
        for u in links:
            if u in seen: continue
            seen.add(u); html = get(u); time.sleep(random.uniform(.6, 1.2))
            c, r, d = claimreview(html)
            if not c or r not in REAL | FAKE or not d: continue
            b = 'new' if d >= '2025-01-01' else 'old' if '2020-01-01' <= d <= '2022-12-31' else None
            if b is None or cnt[b] >= want[b]: continue
            cnt[b] += 1; rows.append({'id': f'st{len(rows)}', 'text': c.strip(), 'label': int(r in FAKE), 'rating': r, 'date': d, 'bucket': b, 'url': u})
        log(f'page {pn}: {cnt}')
        pd.DataFrame(rows).to_csv(SF + '.part', index=False)
    pd.DataFrame(rows).to_csv(SF, index=False); log(f'snopes_time rows {len(rows)} {cnt}')
st = pd.read_csv(SF) if os.path.exists(SF) else pd.DataFrame(columns=['id', 'text', 'label', 'date', 'bucket'])
_d = None
def ddg(kind, q, n=8):
    global _d
    for k in range(5):
        try:
            if _d is None: _d = DDGS(timeout=20)
            res = (_d.text(q[:300], max_results=n, region='us-en', safesearch='off') if kind == 'text'
                   else _d.news(q[:300], max_results=n, region='us-en', safesearch='off')) or []
            time.sleep(random.uniform(1.0, 2.0)); return res
        except Exception as e:
            _d = None; time.sleep(3 * (k + 1))
    return []
def snip(r): return (str(r.get('title', '')) + '. ' + str(r.get('body', ''))).strip()[:700]
def run(name, frame, mode):
    out = f'{E}/{name}.jsonl'; done = set()
    if os.path.exists(out): done = {json.loads(l)['id'] for l in open(out)}
    with open(out, 'a') as f:
        for k, r in enumerate(frame.itertuples()):
            if str(r.id) in done: continue
            q = str(r.text)
            if mode == 'clean':
                ev = [snip(x) for x in ddg('text', q) if not is_fc(x.get('href'))]
            else:  # time-filtered: news items dated strictly before the fact-check
                ev = [snip(x) for x in ddg('news', q, 15) if not is_fc(x.get('url')) and str(x.get('date', ''))[:10] and str(x.get('date', ''))[:10] < str(r.date)]
            f.write(json.dumps({'id': str(r.id), 'ev': ev[:5]}) + '\n'); f.flush()
            if k % 100 == 0: log(f'{name} {k}/{len(frame)}')
me = pd.read_csv(f'{D}/mediaeval_clean.csv', dtype={'id': str})
fd = pd.read_csv(f'{D}/fakeddit_clean.csv', dtype={'id': str}); fd = fd[fd.split.isin(['validation','val'])].sample(1000, random_state=0)
run('sn_new_time', st[st.bucket == 'new'], 'time')
run('sn_new_clean', st[st.bucket == 'new'], 'clean')
run('sn_old_clean', st[st.bucket == 'old'], 'clean')
run('me_clean', me, 'clean')
run('fd_clean', fd, 'clean')
open(f'{W}/RETR_DONE', 'w').write('ok'); log('RETR_DONE')
