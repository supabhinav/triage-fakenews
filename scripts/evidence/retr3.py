# Leak-free (date-bounded) evidence for the NEW Snopes claims (fact-check published 2025+), protocol fixed before any scoring:
#  (a) Google News RSS search with after:/before: operators, window [fact-check date - 365 d, fact-check date); every item's pubDate is
#      re-checked to be strictly before the fact-check date; fact-check outlets/titles removed. Evidence = "[date] headline - outlet".
#  (b) Wikipedia lead section AS IT STOOD the day before the fact-check (revision API, rvstart=date, rvdir=older); articles created later
#      have no such revision and are dropped automatically.
# Query = up to 8 content words of the claim (fallback 5 words if <3 news hits). Max 2 wiki + 4 news items. No tuning on labels.
import os, re, json, time, random, html
import pandas as pd, requests
from email.utils import parsedate_to_datetime
W = '/kaggle/working'; D = f'{W}/data'; E = f'{D}/ev2'; os.makedirs(E, exist_ok=True)
H = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36'}
WH = {'User-Agent': 'triage-research/0.1 (academic study; contact via github triage-fakenews)'}
FC = ['snopes', 'politifact', 'factcheck', 'fact check', 'fact-check', 'fullfact', 'full fact', 'leadstories', 'lead stories', 'checkyourfact',
      'truthorfiction', 'hoax', 'debunk', 'misleading', 'false claim', 'fake', 'rumor', 'rumour', 'verify', 'verifies', 'afp', 'reuters fact',
      'usa today fact', 'ap fact', 'newschecker', 'boom live', 'alt news', 'vishvas', 'misinformation', 'disinformation', 'scam']
def is_fc(s): s = (s or '').lower(); return any(k in s for k in FC)
STOP = set('a an the and or but of to in on at for from by with as is are was were be been being this that these those it its it\'s he she they them his her their '
           'you your we our i me my not no yes do does did has have had will would can could should may might must shall than then there here who whom which what '
           'when where why how all any some more most such only own same so too very just about after before over under again further once into out up down off '
           'claim claims says said shows show video photo image post posts viral real true false new news report reported reports also'.split())
def kw(t, n):
    w = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]+", str(t)); out, seen = [], set()
    for x in w:
        l = x.lower().strip("'")
        if l in STOP or len(l) < 3 or l in seen: continue
        seen.add(l); out.append(x)
    caps = [x for x in out if x[0].isupper()]; rest = [x for x in out if not x[0].isupper()]
    return (caps + rest)[:n]
def get(u, h=H, js=False):
    for k in range(4):
        try:
            r = requests.get(u, headers=h, timeout=25)
            if r.status_code == 200: return r.json() if js else r.text
            time.sleep(4 * (k + 1))
        except Exception: time.sleep(3 * (k + 1))
    return None
def gnews(words, d0, d1):
    q = '+'.join(requests.utils.quote(w) for w in words) + f'+after:{d0}+before:{d1}'
    x = get(f'https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en') or ''
    time.sleep(random.uniform(1.2, 2.2)); out = []
    for it in re.findall(r'<item>(.*?)</item>', x, re.S):
        t = html.unescape(re.sub(r'<.*?>', '', (re.search(r'<title>(.*?)</title>', it, re.S) or [None, ''])[1]))
        src = html.unescape((re.search(r'<source[^>]*>(.*?)</source>', it, re.S) or [None, ''])[1])
        surl = (re.search(r'<source url="([^"]*)"', it) or [None, ''])[1]
        try: pd_ = parsedate_to_datetime((re.search(r'<pubDate>(.*?)</pubDate>', it) or [None, ''])[1]).strftime('%Y-%m-%d')
        except Exception: continue
        out.append((pd_, t, src, surl))
    return out
def strip_wiki(s):
    for _ in range(6): s = re.sub(r'\{\{[^{}]*\}\}', '', s)
    s = re.sub(r'<ref[^>]*/>', '', s); s = re.sub(r'<ref.*?</ref>', '', s, flags=re.S); s = re.sub(r'<[^>]+>', '', s)
    s = re.sub(r'\[\[(?:File|Image|Category):[^\]]*\]\]', '', s); s = re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]', r'\1', s)
    s = re.sub(r"'{2,}", '', s); s = re.sub(r'\{\|.*?\|\}', '', s, flags=re.S); s = re.sub(r'\s+', ' ', s)
    return s.strip()
def wiki(words, d1):
    j = get('https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=3&format=json&srsearch=' + requests.utils.quote(' '.join(words)), WH, True)
    out = []
    for hit in ((j or {}).get('query', {}).get('search', []))[:3]:
        r = get('https://en.wikipedia.org/w/api.php?action=query&prop=revisions&rvlimit=1&rvdir=older&rvprop=timestamp|content&rvslots=main&rvsection=0'
                f'&format=json&formatversion=2&rvstart={d1}T00:00:00Z&titles=' + requests.utils.quote(hit['title']), WH, True)
        try: rv = r['query']['pages'][0]['revisions'][0]
        except Exception: continue
        if rv['timestamp'][:10] >= d1: continue
        txt = strip_wiki(rv['slots']['main']['content'])
        if len(txt) > 80 and not txt.lower().startswith('#redirect'): out.append(f"Wikipedia, {hit['title']} (revision {rv['timestamp'][:10]}): {txt[:600]}")
        if len(out) >= 2: break
    return out
st = pd.read_csv(f'{D}/snopes_time.csv', dtype={'id': str}); nw = st[st.bucket == 'new']
out = f'{E}/sn_new_time2.jsonl'; done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
with open(out, 'a') as f:
    for k, r in enumerate(nw.itertuples()):
        if r.id in done: continue
        d1 = str(r.date)[:10]; d0 = (pd.Timestamp(d1) - pd.Timedelta(days=365)).strftime('%Y-%m-%d')
        news = gnews(kw(r.text, 8), d0, d1)
        if len(news) < 3: news += gnews(kw(r.text, 5), d0, d1)
        seen, nev = set(), []
        for pdt, t, src, surl in news:
            if not (pdt < d1) or is_fc(t) or is_fc(src) or is_fc(surl) or t in seen: continue
            seen.add(t); nev.append(f'[{pdt}] {t}')
            if len(nev) >= 4: break
        wev = wiki(kw(r.text, 6), d1)
        f.write(json.dumps({'id': r.id, 'ev': wev + nev, 'n_news': len(nev), 'n_wiki': len(wev), 'date': d1}) + '\n'); f.flush()
        if k % 50 == 0: print(time.strftime('%H:%M:%S'), k, len(nev), len(wev), flush=True)
open(f'{W}/RETR3_DONE', 'w').write('ok'); print('RETR3_DONE', flush=True)
