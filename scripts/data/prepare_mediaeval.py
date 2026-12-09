# Build data/mediaeval_clean.csv from the public MediaEval 2016 "Verifying Multimedia Use" TEST set
# (github.com/MKLab-ITI/image-verification-corpus). Steps: drop video posts (image_id points to a YouTube .txt),
# strip URLs, language id (lingua 2.2.0), dedup on normalised text (RT prefix removed). Primary eval = English rows.
import os, re, csv, io, sys, zipfile, urllib.request, subprocess, hashlib
import pandas as pd
W = os.environ.get('FND_WORK', 'work'); D = f'{W}/data'; ME = f'{D}/mediaeval'; os.makedirs(ME, exist_ok=True)
SRC = os.environ.get('ME_SRC')  # optional local clone (for testing)
BASE = 'https://raw.githubusercontent.com/MKLab-ITI/image-verification-corpus/master/mediaeval2016/testset/'
def get(name):
    p = f'{ME}/{name}'
    if not os.path.exists(p):
        if SRC: import shutil; shutil.copy(f'{SRC}/mediaeval2016/testset/{name}', p)
        else: urllib.request.urlretrieve(BASE + name, p)
    return p
gt = get('posts_groundtruth.txt'); zp = get('Mediaeval2016_TestSet_Images.zip')
IMG = f'{ME}/images'
if not os.path.exists(IMG):
    with zipfile.ZipFile(zp) as z: z.extractall(ME)
    os.rename(f'{ME}/Mediaeval2016_TestSet_Images', IMG)
from lingua import LanguageDetectorBuilder  # lingua-language-detector==2.2.0 (pinned: language ids decide the English subset)
d = pd.read_csv(gt, sep='\t', quoting=csv.QUOTE_NONE, dtype=str)
print('raw posts', len(d), d.label.value_counts().to_dict())
files = {os.path.splitext(f)[0]: f for f in os.listdir(IMG)}
d['img_file'] = d.image_id.map(files)
vid = d.img_file.isna() | d.img_file.str.endswith('.txt')
print('video / missing-image posts dropped:', int(vid.sum())); d = d[~vid].copy()
def clean(t):
    t = t.replace('\\n', ' '); t = re.sub(r'https?://\S+', ' ', t); t = t.replace('&amp;', '&')
    return re.sub(r'\s+', ' ', t).strip()
d['text'] = d.post_text.map(clean)
det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()
def lang(t):
    t2 = re.sub(r'[#@](\w+)', r'\1', t); l = det.detect_language_of(t2) if len(t2) > 3 else None
    return l.iso_code_639_1.name.lower() if l else 'und'
d['lang'] = d.text.map(lang)
d['norm'] = (d.text.str.lower().str.replace(r'^rt @\w+:? ', '', regex=True)
             .str.replace(r'[^\w ]', '', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip())
d = d[d.norm.str.len() > 0].drop_duplicates('norm')
out = pd.DataFrame({'id': 'me' + d.post_id, 'text': d.text, 'label': (d.label == 'fake').astype(int),
                    'image_id': d.image_id, 'event': d.image_id.str.rsplit('_', n=1).str[0],
                    'image_path': IMG + '/' + d.img_file, 'lang': d.lang, 'en': (d.lang == 'en').astype(int)}).reset_index(drop=True)
out.to_csv(f'{D}/mediaeval_clean.csv', index=False)
en = out[out.en == 1]
print(f'all-language dedup {len(out)} (fake {out.label.mean():.3f}) | ENGLISH primary {len(en)} (fake {en.label.mean():.3f}), '
      f'{en.image_id.nunique()} images, {en.event.nunique()} events')
print('ids md5', hashlib.md5(','.join(sorted(en.id)).encode()).hexdigest())
