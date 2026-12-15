# Reverse image search evidence (SNIFFER-style "image-based retrieval"). Uploads each post's image to a reverse image
# search engine (PicImageSearch 3.12: Bing visual search / Yandex / Google Lens) and stores the pages that contain the
# image (title, snippet, url) + the engine's best-guess label. Raw results are kept; leak filtering is done in rev_build.py.
# usage: python rev_retrieve.py ENGINE DS [N]      ENGINE = bing|yandex|lens ; DS = snopes|me|fd ; N = only first N images (test)
# resumable; one query per unique image; output data/evidence/{DS}_rev{ENGINE}_raw.jsonl
import os, sys, json, time, random, asyncio, subprocess
try: import PicImageSearch  # noqa
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'PicImageSearch==3.12.11'], check=True)
from PicImageSearch import Network, Bing, Yandex, GoogleLens
import pandas as pd
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'
ENG, DS = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else None
cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str})
imgs = list(dict.fromkeys(p for p in cl.image_path if isinstance(p, str)))
if N: imgs = imgs[:N]
out = f'{EV}/{DS}_rev{ENG}_raw.jsonl' if not N else f'{EV}/test_{DS}_rev{ENG}.jsonl'
done = set()
if os.path.exists(out):
    for l in open(out):
        try: x = json.loads(l); done.add(x['image_path']) if x.get('ok') else None
        except Exception: pass
todo = [p for p in imgs if p not in done]
print(ENG, DS, 'images', len(imgs), 'todo', len(todo), flush=True)
def shrink(p):  # upload a <=1024px JPEG (engines reject big files; faster)
    from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True; import io
    im = Image.open(p).convert('RGB'); im.thumbnail((1024, 1024)); b = io.BytesIO(); im.save(b, 'JPEG', quality=88); return b.getvalue()
def parse(r):
    items, guess, related = [], None, []
    if ENG == 'bing':
        guess = r.best_guess
        items = [{'url': x.url, 'title': x.name, 'body': '', 'kind': 'pages_including'} for x in r.pages_including]
        items += [{'url': x.url, 'title': x.name, 'body': '', 'kind': 'visual'} for x in r.visual_search[:10]]
        related = [x.text for x in r.related_searches][:8]
        for e in r.entities[:3]:
            items.append({'url': '', 'title': getattr(e, 'name', '') or '', 'body': getattr(e, 'description', '') or '', 'kind': 'entity'})
    elif ENG == 'yandex':
        items = [{'url': x.url, 'title': x.title, 'body': x.content, 'source': x.source, 'kind': 'sites'} for x in r.raw[:60]]
    else:
        items = [{'url': x.url, 'title': x.title, 'body': '', 'source': getattr(x, 'site_name', ''), 'kind': 'exact'} for x in r.raw]
        related = [getattr(x, 'title', '') for x in getattr(r, 'related_searches', [])][:8]
    return items, guess, related
async def main():
    async with Network(timeout=40) as client:
        eng = {'bing': lambda: Bing(client=client), 'yandex': lambda: Yandex(client=client),
               'lens': lambda: GoogleLens(client=client, search_type='exact_matches', hl='en', country='US')}[ENG]()
        t0 = time.time(); nok = 0; fails = 0
        with open(out, 'a') as f:
            for k, p in enumerate(todo):
                rec = {'image_path': p, 'engine': ENG, 'ok': False}
                for a in range(3):
                    try:
                        r = await eng.search(file=shrink(p)); items, guess, related = parse(r)
                        rec.update(ok=True, url=str(getattr(r, 'url', '')), best_guess=guess, related=related, items=items); break
                    except Exception as e:
                        rec['err'] = f'{type(e).__name__}: {str(e)[:200]}'; await asyncio.sleep(5 * (a + 1))
                nok += rec['ok']; fails = 0 if rec['ok'] and rec.get('items') else fails + 1
                f.write(json.dumps(rec) + '\n'); f.flush()
                if k < 5 or k % 25 == 0:
                    print(f'  {ENG} {DS} {k}/{len(todo)} {time.time()-t0:.0f}s ok={nok} n_items={len(rec.get("items", []))} guess={rec.get("best_guess")} '
                          f'| {[i["title"][:50] for i in rec.get("items", [])[:2]]} {rec.get("err", "")[:120]}', flush=True)
                if fails >= 25: print('  25 empty/failed in a row -> stop (blocked?)', flush=True); break
                await asyncio.sleep(random.uniform(1.5, 3.0))
asyncio.run(main())
print(ENG, DS, 'REV DONE', flush=True)
