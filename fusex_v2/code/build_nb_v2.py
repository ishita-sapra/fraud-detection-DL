"""Builds the corrected QR-FuseX notebook. Usage: python build_nb.py <out.ipynb>"""
import sys, nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# QR-FuseX v2: Cross-Attentive Dual-View Payment QR Fraud Detection
**Independent fusion experiment — not an E1–E7 extension** | PyTorch · Colab or local (CUDA / Apple MPS / CPU)

**Research idea.** Instead of late fusion (concatenating pooled CNN and payload embeddings), this model lets two views interact at token level: **(A)** spatial tokens from the QR image and **(B)** byte tokens from the *decoded* QR payload. A **bidirectional cross-attention layer** exchanges evidence between the views, and a **learnable gate** mixes the image-only, payload-only and joint logits. *Modality dropout* during training discourages over-reliance on one view.

**Dataset:** BanglaQR-Quish v2 (`metadata.csv`, `benign.zip`, `malicious.zip`; Mendeley `10.17632/pz95pr8pyd.2`). Labels mark generated manipulations, **not real fraudulent payments**.

**Two facts from our audit (worklog, EDA) that shape this notebook:**
1. **Image = f(payload).** Re-rendering a decoded payload (QR v11, ECC M, box 10, border 4) reproduces the dataset PNG pixel-for-pixel. The two views carry *the same bits*; this experiment tests whether different *representations* help, not whether they carry independent evidence.
2. **Generator artifacts saturate the original test set.** Malicious payloads contain sentinels (`*.example.test` URLs; account fields starting `9999/7777/8888`, signatures starting `DEAD`). A char n-gram baseline reaches AUC ≈ 1.0. So, besides the original test split, every model is also scored on an **artifact-neutralised test set** (same test pairs, sentinels replaced with realistic values, images re-rendered pixel-exactly). That set is never used for training, model selection or thresholds.

**Leakage controls:** pair-grouped split (a malicious code and its benign source never cross partitions); no `attack_type`, `provider_family`, IDs or file names enter any model; checkpoint and threshold selection on validation only; every model gets its own validation threshold. Report **observed** metrics only; a high score is not deployment readiness.

**Version 2 (this notebook).** v1 results are preserved in `outputs/results_v1/`. v2 changes, all motivated by the v1 three-seed diagnostics (see Section 17):
1. *Artifact-neutralised training augmentation* (URL-injection rows of the **train** split; URLs from hosts disjoint from the test URLs), applied identically to fusion and both unimodal baselines.
2. *Neutralised validation set* (val split, train-split donors, a third disjoint URL pool); checkpoint selection uses mean AP over original + neutralised validation, thresholds maximise mean F1 over both.
3. *Equal-weight deep supervision* in QR-FuseX (image, payload and joint heads each weighted 1.0 instead of 0.2/0.2/0.1).
The neutralised **test** set is constructed exactly as in v1 (identical rows, URLs and donors), so v1 and v2 test metrics are directly comparable.

**Change log versus the first draft of this notebook** (details in the final section): payload no longer truncated at 192 bytes; image resolution set to exactly 2 px per QR module; positional embeddings for image tokens; *separately trained* unimodal baselines for the ΔF1 comparison; per-model validation thresholds; the validation-loss tie-break that the text promised is implemented; shortcut baselines and the neutralised test set added; macOS/MPS support.
''')

md(r'''
## 0. Setup and reproducibility
Colab: **Runtime → Change runtime type → GPU**, dataset at `MyDrive/QR_Fraud_Project/raw/`. Locally, the dataset goes in `QR_Fraud_Project/raw/` next to this notebook (or set `QRF_BASE`). Decoder: zxing-cpp, with OpenCV as fallback.
''')
code(r'''
import importlib.util, subprocess, sys
_need={'zxingcpp':'zxing-cpp','cv2':'opencv-python-headless','pandas':'pandas','sklearn':'scikit-learn','matplotlib':'matplotlib',
       'tqdm':'tqdm','PIL':'pillow','qrcode':'qrcode','kagglehub':'kagglehub','torch':'torch'}
_missing=[pkg for mod,pkg in _need.items() if importlib.util.find_spec(mod) is None]
if _missing:
    print('Installing:',_missing); subprocess.check_call([sys.executable,'-m','pip','install','-q',*_missing])
else: print('All dependencies present.')
''')
code(r'''
import os, re, json, random, zipfile, shutil, time, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from tqdm.auto import tqdm
import cv2, qrcode
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, precision_recall_curve, brier_score_loss, classification_report)
from IPython.display import display
try:
    import zxingcpp
except ImportError:
    zxingcpp = None
try:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE=Path('/content/drive/MyDrive/QR_Fraud_Project')
    CACHE=Path('/content/qr_fusex_cache')  # local disk: much faster than Drive reads
    IN_COLAB=True
except ImportError:
    BASE=Path(os.environ.get('QRF_BASE', Path.cwd()/'QR_Fraud_Project'))
    CACHE=BASE/'cache'
    IN_COLAB=False
SEED=int(os.environ.get('QRF_SEED',42))   # model-init / training seed (vary for multi-seed runs)
SPLIT_SEED=42                             # data split + neutralised test set stay fixed across seeds
RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX_v2'/f'seed_{SEED}'   # v1 results live in outputs/results_v1/
OUT.mkdir(parents=True,exist_ok=True)
CACHE.mkdir(parents=True,exist_ok=True)

def seed_everything(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
seed_everything()
torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
if torch.cuda.is_available(): DEVICE=torch.device('cuda')
elif torch.backends.mps.is_available(): DEVICE=torch.device('mps')
else: DEVICE=torch.device('cpu')
print('Device:',DEVICE,'| Data:',RAW,'| Results:',OUT)

# QR v11 = 61 modules + 2x4 quiet zone = 69 modules; source PNGs are 690 px (10 px/module).
# 138 px gives exactly 2 px per module, so every module survives resizing. (96 px = 1.39 px/module aliased the code.)
IMG_SIZE=138
MAX_BYTES=384      # longest decoded payload is ~344 bytes; 192 truncated 62% of payloads
BATCH_SIZE=128
EPOCHS=int(os.environ.get('QRF_EPOCHS',20)); PATIENCE=5; LR=3e-4; WEIGHT_DECAY=1e-3
# v2: probability that a train URL-injection row is swapped for its neutralised variant in a given epoch
AUG_P=float(os.environ.get('QRF_AUG_P',0.5))
# v2: auxiliary loss weights (image, payload, joint). v1 used 0.2, 0.2, 0.1.
AUX_IMG,AUX_PAY,AUX_JOINT=[float(v) for v in os.environ.get('QRF_AUX','1.0,1.0,1.0').split(',')]
NUM_WORKERS=0      # images are pre-cached in RAM; worker processes would only add pickling overhead (and break on macOS spawn)
''')

md(r'''
## 1. Load metadata and build the pair-grouped split
Every malicious row is grouped with its **benign source**, so a pair never straddles partitions. If the audit manifest from Notebook 01 exists, its split is reused verbatim; otherwise the identical procedure (GroupShuffleSplit, seed 42, 70/15/15) is rerun, which reproduces the EDA split (35,000 / 7,500 / 7,500).
''')
code(r'''
needed=[RAW/'metadata.csv', RAW/'benign.zip',RAW/'malicious.zip']
missing=[str(p) for p in needed if not p.exists()]
if missing: raise FileNotFoundError('Missing dataset inputs: '+', '.join(missing))
df=pd.read_csv(RAW/'metadata.csv',encoding='utf-8-sig')   # file starts with a UTF-8 BOM
req={'image_name','label','attack_type','provider_family','source_benign_image_name'}
assert req.issubset(df.columns),f'Missing: {req-set(df.columns)}'
def norm_id(x):
    if pd.isna(x) or not str(x).strip(): return ''
    return Path(str(x).strip()).stem

def normalize_label(x):
    v=str(x).strip().lower()
    if v in ['0','benign','legitimate','safe']:return 0
    if v in ['1','malicious','fraud','tampered']:return 1
    raise ValueError('Unexpected label value: '+str(x))
df['y']=df.label.map(normalize_label).astype(int)
df['image_id']=df.image_name.map(norm_id)
assert df.image_id.is_unique,'Ambiguous image IDs'
benign_ids=set(df.loc[df.y.eq(0),'image_id'])
def group_of(row):
    src=norm_id(row['source_benign_image_name'])
    if row['y']==1 and not src: raise ValueError('Missing malicious source lineage: '+row['image_id'])
    return src if row['y']==1 else row['image_id']
df['source_group']=df.apply(group_of,axis=1)
missing_sources=set(df.loc[df.y.eq(1),'source_group'])-benign_ids
assert not missing_sources, f'{len(missing_sources)} malicious rows point to unknown benign sources'

audit_path=BASE/'outputs'/'banglaqr_manifest_grouped.csv'
if audit_path.exists():
    audit=pd.read_csv(audit_path)
    assert {'image_name','split'}.issubset(audit.columns)
    audit['image_id']=audit.image_name.map(norm_id)
    assert audit.image_id.is_unique
    df=df.merge(audit[['image_id','split']],on='image_id',how='left',validate='one_to_one')
    assert df.split.notna().all(),'Audit manifest incomplete; please repair before training.'
    print('Split loaded from audit manifest:',audit_path)
else:
    gss=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=SPLIT_SEED)
    tr,rest=next(gss.split(df,groups=df.source_group))
    rest_df=df.iloc[rest]
    gss2=GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SPLIT_SEED+1)
    va_sub,te_sub=next(gss2.split(rest_df,groups=rest_df.source_group))
    df['split']='train'; df.loc[df.index[rest],'split']='val'
    df.loc[rest_df.index[te_sub],'split']='test'
    print('No audit manifest found; split rebuilt with GroupShuffleSplit(seed=42).')
df=df.reset_index(drop=True)
assert set(df.split)=={'train','val','test'}
assert df.groupby('source_group').split.nunique().max()==1, 'Source lineage leaks across splits'
print(pd.crosstab(df.split,df.y,margins=True))
print('Source groups:',df.groupby('split').source_group.nunique().to_dict())
display(pd.crosstab(df.split,df.attack_type,normalize='index').round(3))
''')

md(r'''
## 2. Extract images, cache them at model resolution
The archives are extracted once to a local cache. Each PNG is then resized (INTER_AREA, 690 → 138 px, exact 5:1) and stored in one `uint8` array, so training never touches the PNGs again.
''')
code(r'''
IMG_ROOT=CACHE/'images'
for folder in ('benign','malicious'):
    dest=IMG_ROOT/folder; dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(RAW/f'{folder}.zip') as z:
        entries=[e for e in z.infolist() if not e.is_dir() and Path(e.filename).suffix.lower() in {'.png','.jpg','.jpeg'}]
        todo=[e for e in entries if not (dest/Path(e.filename).name).exists()]
        for e in tqdm(todo,desc='Extract '+folder):
            with z.open(e) as src, open(dest/Path(e.filename).name,'wb') as dst: shutil.copyfileobj(src,dst)
files={}
for folder in ('benign','malicious'):
    for p in (IMG_ROOT/folder).iterdir():
        if p.suffix.lower() in ('.png','.jpg','.jpeg'):
            key=(folder,p.stem)
            if key in files: raise RuntimeError('Duplicate file stem: '+str(key))
            files[key]=str(p)
df['image_path']=[files.get(('malicious' if y else 'benign',image_id),'') for y,image_id in zip(df.y,df.image_id)]
assert df.image_path.ne('').all(),f'Missing {df.image_path.eq("").sum()} images; inspect ZIP names'
print('Mapped',len(df),'images')

def to_model_res(img):
    return cv2.resize(img,(IMG_SIZE,IMG_SIZE),interpolation=cv2.INTER_AREA)
def load_small(path):
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im is None: raise RuntimeError('Unreadable image '+str(path))
    return to_model_res(im)
IMG_CACHE=CACHE/f'images_{IMG_SIZE}px.npy'; IMG_INDEX=CACHE/f'images_{IMG_SIZE}px_ids.csv'
if IMG_CACHE.exists() and IMG_INDEX.exists() and pd.read_csv(IMG_INDEX).image_id.tolist()==df.image_id.tolist():
    ALL_IMAGES=np.load(IMG_CACHE)
else:
    ALL_IMAGES=np.stack([load_small(p) for p in tqdm(df.image_path,desc=f'Resize to {IMG_SIZE}px')])
    np.save(IMG_CACHE,ALL_IMAGES); df[['image_id']].to_csv(IMG_INDEX,index=False)
print('Image cache:',ALL_IMAGES.shape,ALL_IMAGES.dtype,f'{ALL_IMAGES.nbytes/1e9:.2f} GB')
''')

md(r'''
## 3. Decode each QR once — payload bytes, not attack metadata
The decoder runs on the image itself. Unreadable codes would receive an empty payload plus the `MISSING` token; because a missing decode can itself become a shortcut, coverage is reported **by class and split**. Raw payloads stay in the local cache and are never exported with predictions.
''')
code(r'''
DECODE_CACHE=CACHE/'decoded_payloads.csv'   # sensitive: raw identifiers, keep private
def decode_array(img):
    if zxingcpp is not None:
        try:
            for res in zxingcpp.read_barcodes(img):
                if getattr(res,'text',''): return res.text
        except Exception: pass
    try:
        text,_,_=cv2.QRCodeDetector().detectAndDecode(img)
        return text or ''
    except Exception: return ''
def decode_qr(path):
    img=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    return '' if img is None else decode_array(img)
if DECODE_CACHE.exists():
    dcache=pd.read_csv(DECODE_CACHE,keep_default_na=False,dtype={'image_id':str,'payload':str})
    cache_dict=dict(zip(dcache.image_id,dcache.payload))
else: cache_dict={}
new=0
for image_id,path in tqdm(list(zip(df.image_id,df.image_path)),desc='Decoding QR images'):
    if image_id not in cache_dict:
        cache_dict[image_id]=decode_qr(path); new+=1
if new: pd.DataFrame({'image_id':list(cache_dict),'payload':list(cache_dict.values())}).to_csv(DECODE_CACHE,index=False)
df['payload']=[cache_dict[k] for k in df.image_id]
df['decoded']=df.payload.str.len().gt(0)
display(df.groupby(['split','y']).decoded.agg(['mean','count']))
print('Overall decoding success:',round(100*df.decoded.mean(),2),'%')
if df.decoded.mean()<0.8: warnings.warn('Low decode coverage; missing-payload shortcuts may dominate.')
nbytes=df.payload.map(lambda s: len(s.encode('utf-8')))
print('Payload bytes: max',nbytes.max(),'| mean',round(nbytes.mean(),1),'| truncated at MAX_BYTES:',int((nbytes>MAX_BYTES).sum()))
assert nbytes.max()<=MAX_BYTES, 'Increase MAX_BYTES: payloads would be truncated'

# Exact-duplicate payloads across partitions would leak; check.
dup=df[df.decoded].groupby('payload').split.nunique()
print('Payload strings shared across splits:',int((dup>1).sum()))
assert (dup>1).sum()==0
''')

md(r'''
## 4. Shortcut audit: how much is solvable from generator artifacts?
Before any deep model, three cheap baselines trained on **train only** and scored on validation/test:
* **Rule**: `"example.test" in payload` or an account-style field starting with `9999/7777/8888` or a `DEAD` signature (sentinels found by diffing every malicious payload against its benign twin).
* **Length-only** logistic regression (structure proxy).
* **Char 1–4-gram TF-IDF + logistic regression** (the strong payload baseline from our iteration-1 results).

If these are near-perfect, the original test set cannot separate fusion from payload-only, and the neutralised set (next section) is the informative one.
''')
code(r'''
SENTINEL=re.compile(r'example\.test|9999|7777|8888|DEAD')
def rule_score(s): return float(bool(SENTINEL.search(s)))
def quick_scores(name, fn, frames_):
    out={}
    for s,fr in frames_.items():
        p=fn(fr.payload)
        out[s]={'AUC':roc_auc_score(fr.y,p),'AP':average_precision_score(fr.y,p)}
    return pd.DataFrame(out).T.assign(model=name)
split_frames={s:df[df.split.eq(s)] for s in ('val','test')}
tr_df=df[df.split.eq('train')]
len_lr=LogisticRegression(max_iter=1000).fit(tr_df.payload.str.len().to_numpy()[:,None],tr_df.y)
ngram_vec=TfidfVectorizer(analyzer='char',ngram_range=(1,4),min_df=2,sublinear_tf=True,max_features=300_000)
Xtr=ngram_vec.fit_transform(tr_df.payload)                       # vocabulary fit on train only
ngram_lr=LogisticRegression(max_iter=2000,C=1.0).fit(Xtr,tr_df.y)
SHORTCUTS={'Rule (sentinels)':lambda s: np.array([rule_score(x) for x in s]),
           'Length-only LR':lambda s: len_lr.predict_proba(s.str.len().to_numpy()[:,None])[:,1],
           'Char n-gram LR':lambda s: ngram_lr.predict_proba(ngram_vec.transform(s))[:,1]}
shortcut_table=pd.concat([quick_scores(k,f,split_frames) for k,f in SHORTCUTS.items()])
display(shortcut_table.round(4))
''')

md(r'''
## 5. Artifact-neutralised test set (evaluation only)
Built from the **test** pairs only, following iteration 1 (`src/qrfraud/data.py::build_banglaqr_neutral`):
* `provider_gui_url_injection`: the `*.example.test` placeholder in field 26.00 → a real malicious URL (12–25 chars) from the public Kaggle *benign-and-malicious-urls* list.
* `payment_redirection`: every field the attack changed (vs. the benign twin) → the same field from a random **train-split** benign merchant of the same provider.

The EMVCo CRC (tag 63) is recomputed, the QR re-rendered with the dataset's exact settings (verified pixel-exact on real images below) and decoded back; benign test rows are unchanged. Labels stay the same. Caveat: redirected payloads now point to a *different real-looking account*. That is essentially undetectable from the QR alone, so recall on that slice is expected near zero and the overall AUC ceiling is roughly 0.75.
''')
code(r'''
_NESTED_TAGS={f'{i:02d}' for i in range(26,52)}|{'62','64','80'}
def parse_tlv(s,nested=True):
    out={}; i=0
    while i<len(s):
        if i+4>len(s) or not s[i:i+4].isdigit(): return None
        tag,ln=s[i:i+2],int(s[i+2:i+4]); val=s[i+4:i+4+ln]
        if len(val)!=ln: return None
        if nested and tag in _NESTED_TAGS:
            sub=parse_tlv(val,nested=False); out[tag]=sub if sub is not None else val
        else: out[tag]=val
        i+=4+ln
    return out
def crc16_ccitt(data):
    crc=0xFFFF
    for b in data.encode('utf-8'):
        crc^=b<<8
        for _ in range(8):
            crc=((crc<<1)^0x1021) if crc&0x8000 else crc<<1; crc&=0xFFFF
    return crc
def build_tlv(fields,with_crc=True):
    parts=[]
    for tag,val in fields.items():
        if tag=='63' and with_crc: continue
        v=build_tlv(val,with_crc=False) if isinstance(val,dict) else str(val)
        parts.append(f'{tag}{len(v):02d}{v}')
    s=''.join(parts)
    if with_crc: s+='6304'; s+=f'{crc16_ccitt(s):04X}'
    return s
def flatten_tlv(fields):
    flat={}
    for k,v in fields.items():
        if isinstance(v,dict):
            for k2,v2 in v.items(): flat[f'{k}.{k2}']=v2
        else: flat[k]=v
    return flat
def render_qr(text):
    q=qrcode.QRCode(version=11,error_correction=qrcode.constants.ERROR_CORRECT_M,box_size=10,border=4)
    q.add_data(text); q.make(fit=False)
    return np.asarray(q.make_image(fill_color='black',back_color='white').convert('L'))

# 1) Parser round-trip and pixel-exact re-rendering on real images (sanity checks).
chk=df[df.split.eq('train')].sample(200,random_state=SPLIT_SEED)
assert all(build_tlv(parse_tlv(p))==p for p in chk.payload), 'TLV round-trip failed'
for p,path in zip(chk.payload[:25],chk.image_path[:25]):
    assert np.array_equal(render_qr(p),cv2.imread(path,cv2.IMREAD_GRAYSCALE)), 'Re-render is not pixel-exact'
print('TLV round-trip 200/200, pixel-exact re-render 25/25')

# 2) Phishing-URL pool (public Kaggle dataset; offline fallback is generated).
def _kaggle_url_candidates():
    try:
        import kagglehub
        os.environ.setdefault('KAGGLEHUB_CACHE',str(RAW/'kagglehub'))
        csv=next(Path(kagglehub.dataset_download('samahsadiq/benign-and-malicious-urls')).rglob('*.csv'))
        u=pd.read_csv(csv); u=u[u.label.eq('malicious')].url.astype(str)
        u=u[u.str.len().between(12,25)&u.str.match(r'^[\x21-\x7e]+$')&~u.str.contains('example',case=False)]
        u=[x if re.match(r'^https?://',x) else 'http://'+x for x in u]
        print('URL pool: Kaggle malicious URLs,',len(u),'candidates'); return u
    except Exception as e:
        print('URL pool fallback (offline):',e); return None
URL_CANDIDATES=_kaggle_url_candidates()
def phishing_url_pool(n,seed,candidates=None):
    u=candidates if candidates is not None else URL_CANDIDATES
    if u is None:
        rng0=np.random.default_rng(seed); w=['secure','verify','pay','wallet','login','account','update','bd']
        u=[f'http://{rng0.choice(w)}-{rng0.choice(w)}{rng0.integers(10,999)}.{rng0.choice(["com","net","xyz","top"])}' for _ in range(5*n)]
    return list(np.random.default_rng(seed).choice(u,size=n,replace=len(u)<n))

# 3) Neutralise the malicious half of every test pair.
rng=np.random.default_rng(SPLIT_SEED)
test_df=df[df.split.eq('test')]
benign_payload=test_df[test_df.y.eq(0)].set_index('source_group').payload
donors={p:[flatten_tlv(parse_tlv(x)) for x in g.payload] for p,g in df[df.split.eq('train')&df.y.eq(0)].groupby('provider_family')}
mal=test_df[test_df.y.eq(1)]
urls=iter(phishing_url_pool(len(mal),SPLIT_SEED)); USED_TEST_URLS=[]
rows=[];imgs=[];skipped=0
for r in tqdm(mal.itertuples(),total=len(mal),desc='Neutralise test malicious'):
    src=flatten_tlv(parse_tlv(benign_payload[r.source_group])); cur=parse_tlv(r.payload)
    changed=[k for k,v in flatten_tlv(cur).items() if src.get(k)!=v and k!='63']
    if r.attack_type=='provider_gui_url_injection':
        for k in changed:
            a,b=k.split('.') if '.' in k else (k,None)
            new_url=next(urls); USED_TEST_URLS.append(new_url)
            if b: cur[a][b]=new_url
            else: cur[a]=new_url
    else:
        donor=donors[r.provider_family][rng.integers(len(donors[r.provider_family]))]
        for k in changed:
            if k not in donor: continue
            a,b=k.split('.') if '.' in k else (k,None)
            if b: cur[a][b]=donor[k]
            else: cur[a]=donor[k]
    new=build_tlv(cur)
    try: full=render_qr(new)
    except Exception: skipped+=1; continue
    if decode_array(full)!=new: skipped+=1; continue
    rows.append({'image_id':r.image_id+'_neutral','source_group':r.source_group,'y':1,'attack_type':r.attack_type,
                 'provider_family':r.provider_family,'payload':new,'decoded':True,'image_path':''})
    imgs.append(to_model_res(full))
print(f'Neutralised {len(rows)} malicious test payloads, skipped {skipped}')
neutral_mal=pd.DataFrame(rows)
neutral_ben=test_df[test_df.y.eq(0)&test_df.source_group.isin(set(neutral_mal.source_group))]
cols=['image_id','source_group','y','attack_type','provider_family','payload','decoded','image_path']
neutral_df=pd.concat([neutral_ben[cols],neutral_mal[cols]],ignore_index=True)
NEUTRAL_IMAGES=np.concatenate([ALL_IMAGES[neutral_ben.index.to_numpy()],np.stack(imgs)])
assert len(NEUTRAL_IMAGES)==len(neutral_df)
print(pd.crosstab(neutral_df.attack_type,neutral_df.y))
print('Sentinel rule hit-rate after neutralisation (malicious rows):',
      round(np.mean([rule_score(s) for s in neutral_mal.payload]),4),
      '| benign rows:',round(np.mean([rule_score(s) for s in neutral_ben.payload]),4))
display(quick_scores('Rule (sentinels)',SHORTCUTS['Rule (sentinels)'],{'neutral':neutral_df}).round(4))
display(quick_scores('Char n-gram LR',SHORTCUTS['Char n-gram LR'],{'neutral':neutral_df}).round(4))
''')

md(r'''
## 5b. v2: neutralised training augmentation and neutralised validation set
**Why (v1 diagnostics, Section 17):** on the original data every malicious training row carries a generator sentinel, so the cheapest solution is "detect `example.test` / `9999` / `DEAD`". Whether a model *also* learns the general cue (an unexpected URL in the merchant-URL field) was left to chance: v1 FuseX scored 25–40% of neutralised URL-injection codes at ≈0 in two of three seeds. And validation, drawn from the same generator, was saturated (AP = 1.0 from epoch 1–2), so checkpoint selection and thresholds could not see the failure.

* **Train augmentation:** each train `provider_gui_url_injection` row gets one neutralised variant (same procedure as the test set). Each epoch the variant replaces the original with probability `AUG_P`. `payment_redirection` rows are **not** augmented: a neutralised redirection is, by construction, a recombination of two genuine benign payloads, so there is no in-QR evidence to learn and it would only add label noise.
* **Neutralised validation:** every val malicious row is neutralised (both attack types, donors from train benign, like the test set). Used only for checkpoint selection and thresholds.
* **Leakage controls:** URL pools are split by **host**: test hosts (fixed by the v1 test construction) ∩ train hosts ∩ val hosts = ∅, asserted below. Test rows, URLs and donors are identical to v1.
''')
code(r'''
import hashlib, pickle
from urllib.parse import urlsplit
def url_host(u): return (urlsplit(u).hostname or u).lower()
TEST_HOSTS={url_host(u) for u in USED_TEST_URLS}
_pool=[u for u in (URL_CANDIDATES or phishing_url_pool(20000,SPLIT_SEED+7)) if url_host(u) not in TEST_HOSTS]
def _bucket(u): return int(hashlib.sha1(url_host(u).encode()).hexdigest(),16)%5
VAL_URLS=[u for u in _pool if _bucket(u)==0]; TRAIN_URLS=[u for u in _pool if _bucket(u)!=0]
assert not ({url_host(u) for u in TRAIN_URLS}&TEST_HOSTS) and not ({url_host(u) for u in VAL_URLS}&TEST_HOSTS)
assert not ({url_host(u) for u in TRAIN_URLS}&{url_host(u) for u in VAL_URLS})
print(f'URL hosts: test {len(TEST_HOSTS)} | train pool {len(TRAIN_URLS)} | val pool {len(VAL_URLS)} (host-disjoint)')

def neutralise_rows(mal,benign_by_group,url_iter,rng,kinds,desc):
    rows=[];imgs=[];skipped=0
    for r in tqdm(mal.itertuples(),total=len(mal),desc=desc):
        if r.attack_type not in kinds: continue
        src=flatten_tlv(parse_tlv(benign_by_group[r.source_group])); cur=parse_tlv(r.payload)
        changed=[k for k,v in flatten_tlv(cur).items() if src.get(k)!=v and k!='63']
        if r.attack_type=='provider_gui_url_injection':
            for k in changed:
                a,b=k.split('.') if '.' in k else (k,None); u=next(url_iter)
                if b: cur[a][b]=u
                else: cur[a]=u
        else:
            donor=donors[r.provider_family][rng.integers(len(donors[r.provider_family]))]
            for k in changed:
                if k not in donor: continue
                a,b=k.split('.') if '.' in k else (k,None)
                if b: cur[a][b]=donor[k]
                else: cur[a]=donor[k]
        new=build_tlv(cur)
        try: full=render_qr(new)
        except Exception: skipped+=1; continue
        if decode_array(full)!=new: skipped+=1; continue
        rows.append({'image_id':r.image_id,'source_group':r.source_group,'y':1,'attack_type':r.attack_type,
                     'provider_family':r.provider_family,'payload':new,'decoded':True,'image_path':''})
        imgs.append(to_model_res(full))
    return pd.DataFrame(rows),np.stack(imgs),skipped

def cached_neutral(split,kinds,urls,seed):
    path=CACHE/f'v2_neutral_{split}_{IMG_SIZE}px.pkl'
    if path.exists():
        with open(path,'rb') as f: return pickle.load(f)
    part=df[df.split.eq(split)]
    ben=part[part.y.eq(0)].set_index('source_group').payload
    out=neutralise_rows(part[part.y.eq(1)],ben,iter(phishing_url_pool(int(part.y.sum()),seed,urls)),np.random.default_rng(seed),kinds,f'Neutralise {split}')
    with open(path,'wb') as f: pickle.dump(out,f)
    return out
TRAIN_NEUTRAL,TRAIN_NEUTRAL_IMGS,sk_tr=cached_neutral('train',{'provider_gui_url_injection'},TRAIN_URLS,SPLIT_SEED+11)
VAL_NEUTRAL_MAL,VAL_NEUTRAL_IMGS,sk_va=cached_neutral('val',{'provider_gui_url_injection','payment_redirection'},VAL_URLS,SPLIT_SEED+12)
print(f'Train augmentation variants: {len(TRAIN_NEUTRAL)} (skipped {sk_tr}) | neutralised val malicious: {len(VAL_NEUTRAL_MAL)} (skipped {sk_va})')
# no neutralised payload may coincide with any real payload, and no URL used in train/val augmentation appears in the test set
assert not set(TRAIN_NEUTRAL.payload)&set(df.payload) and not set(VAL_NEUTRAL_MAL.payload)&set(df.payload)
print('Sentinel hit-rate, train variants:',round(np.mean([rule_score(s) for s in TRAIN_NEUTRAL.payload]),4),
      '| val variants:',round(np.mean([rule_score(s) for s in VAL_NEUTRAL_MAL.payload]),4))
''')

md(r'''
## 6. Byte tokens + visual tensors
Byte IDs: PAD=0, MISSING=1, byte values 0–255 shifted by +2, no truncation (asserted above). Images: grayscale, 138×138, scaled to [0,1]. No flips or rotations (they change the code); mild contrast/brightness jitter on the training split only.
''')
code(r'''
PAD=0; MISSING=1; VOCAB=258
def encode_payload(s,max_len=MAX_BYTES):
    arr=np.zeros(max_len,dtype=np.int64)
    if not s: arr[0]=MISSING; return arr
    raw=str(s).encode('utf-8',errors='replace')
    assert len(raw)<=max_len, 'payload longer than MAX_BYTES'
    arr[:len(raw)]=np.frombuffer(raw,dtype=np.uint8).astype(np.int64)+2
    return arr
class QRDataset(Dataset):
    def __init__(self,frame,images,train=False,alt=None):
        assert len(frame)==len(images)
        self.images=images; self.train=train
        self.y=frame.y.to_numpy(np.float32)
        self.tokens=np.stack([encode_payload(p) for p in frame.payload])
        self.alt=alt is not None
        if self.alt:   # v2: (variant frame, variant images, row -> variant index or -1)
            af,ai,idx=alt; self.alt_images=ai; self.alt_tokens=np.stack([encode_payload(p) for p in af.payload]); self.alt_index=idx
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        img=self.images[i]; tok=self.tokens[i]
        if self.alt and self.alt_index[i]>=0 and random.random()<AUG_P:
            j=self.alt_index[i]; img=self.alt_images[j]; tok=self.alt_tokens[j]
        x=img.astype(np.float32)/255.
        if self.train and random.random()<0.3:
            x=np.clip(x*random.uniform(.90,1.10)+random.uniform(-.025,.025),0,1)
        return (torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0),torch.from_numpy(tok),
                torch.tensor(self.y[i]),torch.tensor(i))
frames={s:df[df.split.eq(s)].reset_index(drop=True) for s in ('train','val','test')}
IMGS={s:ALL_IMAGES[df.index[df.split.eq(s)].to_numpy()] for s in frames}
frames['neutral']=neutral_df; IMGS['neutral']=NEUTRAL_IMAGES
# v2: neutralised validation = original val benign rows + neutralised val malicious rows (1:1, mirrors the neutral test set)
_vb=frames['val'][frames['val'].y.eq(0)&frames['val'].source_group.isin(set(VAL_NEUTRAL_MAL.source_group))]
frames['val_neutral']=pd.concat([_vb[cols],VAL_NEUTRAL_MAL[cols]],ignore_index=True)
IMGS['val_neutral']=np.concatenate([IMGS['val'][_vb.index.to_numpy()],VAL_NEUTRAL_IMGS])
_pos={k:i for i,k in enumerate(TRAIN_NEUTRAL.image_id)}
TRAIN_ALT=(TRAIN_NEUTRAL,TRAIN_NEUTRAL_IMGS,np.array([_pos.get(k,-1) for k in frames['train'].image_id]))
print('Train rows with a neutralised variant:',int((TRAIN_ALT[2]>=0).sum()),'| val_neutral:',frames['val_neutral'].y.value_counts().to_dict())
def make_loader(split,train=False,shuffle=False,alt=None):
    g=torch.Generator(); g.manual_seed(SEED)
    return DataLoader(QRDataset(frames[split],IMGS[split],train=train,alt=alt),batch_size=BATCH_SIZE,shuffle=shuffle,
                      num_workers=NUM_WORKERS,pin_memory=(DEVICE.type=='cuda'),generator=g)
loaders={'train':make_loader('train',train=True,shuffle=True,alt=TRAIN_ALT),'val':make_loader('val'),'val_neutral':make_loader('val_neutral')}
x,t,y,i=next(iter(loaders['train']))
print('Visual:',tuple(x.shape),'Byte tokens:',tuple(t.shape),'Labels:',tuple(y.shape),y.dtype)
assert t.max()<VOCAB
''')

md(r'''
## 7. Architecture: bidirectional cross-attention + gated mixture
A compact **QR-CNN** turns the 138 px image into 9×9 visual tokens (with a learned **positional embedding**, otherwise cross-attention could not tell *where* a pattern sits in the code). A **byte Transformer** encodes the payload (learned positions, padding mask). Two cross-attention directions exchange evidence; pooled unimodal and cross-view vectors feed a joint head, and a softmax gate mixes the **image-only, payload-only and joint** logits. All three paths receive explicit losses, so ablations are meaningful.

For the headline ΔF1, the jointly trained heads are *not* a fair unimodal baseline (their encoders also receive fusion gradients). Section 8 therefore also trains **standalone** image-only and payload-only models with the same encoders, optimiser, budget and selection rule.
''')
code(r'''
class QRImageEncoder(nn.Module):
    def __init__(self,d=96):
        super().__init__()
        layers=[]; cin=1
        for cout in [32,48,64,d]:
            layers += [nn.Conv2d(cin,cout,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(cout),nn.GELU()]
            cin=cout
        self.net=nn.Sequential(*layers)
        side=IMG_SIZE
        for _ in range(4): side=(side+1)//2
        self.n_tokens=side*side
        self.pos=nn.Parameter(torch.zeros(1,self.n_tokens,d)); nn.init.trunc_normal_(self.pos,std=.02)
    def forward(self,x):
        z=self.net(x).flatten(2).transpose(1,2)     # B, 81, d for 138 px
        return z+self.pos

class EncoderLayer(nn.TransformerEncoderLayer):
    # need_weights=True routes attention through PyTorch's explicit softmax+dropout path instead of the fused
    # SDPA kernel, which on Apple MPS does not support attention dropout. Same maths on every device.
    def _sa_block(self,x,attn_mask,key_padding_mask,is_causal=False):
        x=self.self_attn(x,x,x,attn_mask=attn_mask,key_padding_mask=key_padding_mask,need_weights=True)[0]
        return self.dropout1(x)

class QRByteEncoder(nn.Module):
    def __init__(self,d=96,layers=2,heads=4):
        super().__init__()
        self.embed=nn.Embedding(VOCAB,d,padding_idx=PAD)
        self.position=nn.Embedding(MAX_BYTES,d)
        layer=EncoderLayer(d_model=d,nhead=heads,dim_feedforward=4*d,
                                         dropout=.1,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,num_layers=layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d)
    def forward(self,tokens):
        L=int(tokens.ne(PAD).sum(1).max().clamp_min(1))   # trim batch to longest sequence (padding is masked anyway)
        tokens=tokens[:,:L]
        pos=torch.arange(L,device=tokens.device).unsqueeze(0)
        mask=tokens.eq(PAD)
        z=self.embed(tokens)+self.position(pos)
        return self.norm(self.enc(z,src_key_padding_mask=mask)),mask

def masked_mean(z,mask=None):
    if mask is None: return z.mean(dim=1)
    good=(~mask).unsqueeze(-1).to(z.dtype)
    return (z*good).sum(dim=1)/good.sum(dim=1).clamp_min(1)

class QRFuseX(nn.Module):
    def __init__(self,d=96):
        super().__init__()
        self.image=QRImageEncoder(d); self.byte=QRByteEncoder(d)
        self.i_to_p=nn.MultiheadAttention(d,4,dropout=.1,batch_first=True)
        self.p_to_i=nn.MultiheadAttention(d,4,dropout=.1,batch_first=True)
        self.img_norm=nn.LayerNorm(d); self.pay_norm=nn.LayerNorm(d)
        self.img_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        self.pay_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        self.joint_head=nn.Sequential(nn.LayerNorm(4*d),nn.Linear(4*d,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
        self.gate=nn.Sequential(nn.LayerNorm(4*d),nn.Linear(4*d,64),nn.GELU(),nn.Linear(64,3))
    def forward(self,x,t,mode='fusion'):
        vi=self.image(x)
        pa,mask=self.byte(t)
        iv=masked_mean(vi); pv=masked_mean(pa,mask)
        li=self.img_head(iv).squeeze(-1)
        lp=self.pay_head(pv).squeeze(-1)
        if mode=='image': return {'logits':li,'image_logits':li,'payload_logits':lp}
        if mode=='payload': return {'logits':lp,'image_logits':li,'payload_logits':lp}
        a,_=self.i_to_p(vi,pa,pa,key_padding_mask=mask,need_weights=True)   # image queries attend to bytes
        b,_=self.p_to_i(pa,vi,vi,need_weights=True)                         # byte queries attend to image tokens
        ia=masked_mean(self.img_norm(vi+a))
        pb=masked_mean(self.pay_norm(pa+b),mask)
        joint=torch.cat([iv,pv,ia,pb],dim=-1)
        lj=self.joint_head(joint).squeeze(-1)
        gates=self.gate(joint).softmax(-1)
        logits=(torch.stack([li,lp,lj],dim=-1)*gates).sum(-1)
        return {'logits':logits,'image_logits':li,'payload_logits':lp,'joint_logits':lj,'gates':gates}

class UniModal(nn.Module):
    """Standalone baseline: the same encoder as in QR-FuseX + a linear head, trained on its own."""
    def __init__(self,modality,d=96):
        super().__init__()
        assert modality in ('image','payload'); self.modality=modality
        self.enc=QRImageEncoder(d) if modality=='image' else QRByteEncoder(d)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
    def forward(self,x,t,mode=None):
        z=masked_mean(self.enc(x)) if self.modality=='image' else masked_mean(*self.enc(t))
        return {'logits':self.head(z).squeeze(-1)}

seed_everything()
model=QRFuseX().to(DEVICE)
with torch.no_grad():
    test_out=model(x[:2].to(DEVICE),t[:2].to(DEVICE))
print('QR-FuseX trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad))
print({k:tuple(v.shape) for k,v in test_out.items()})
''')

md(r'''
## 8. Training: QR-FuseX with auxiliary heads + modality dropout, and standalone baselines
* **Validation** drives early stopping and threshold selection; neither test set is touched until Section 10.
* Checkpoint rule: higher **validation AP**; when AP ties (within 1e-4, common here because AP saturates), lower **validation loss** wins. Patience counts epochs with no improvement under that rule.
* QR-FuseX: example-wise modality dropout (10% image blanked to 0.5, 10% payload replaced by `MISSING`), main loss on the dropped inputs + auxiliary losses (image, payload, joint) on intact inputs. Training AP is reported on intact inputs.
* Standalone image and payload models: plain BCE, same optimiser, schedule, epochs, patience and seed.
''')
code(r'''
def run_epoch(model,loader,optimizer=None,kind='fusion'):
    train=optimizer is not None
    model.train(train)
    loss_sum=0.;pred=[];truth=[]
    for x,t,y,_ in tqdm(loader,leave=False):
        x=x.to(DEVICE);t=t.to(DEVICE);y=y.to(DEVICE)
        with torch.set_grad_enabled(train):
            if train and kind=='fusion':
                r=torch.rand(len(y),device=DEVICE)
                drop_img=r<.10; drop_pay=(r>=.10)&(r<.20)
                xf=x.clone(); tf=t.clone()
                xf[drop_img]=.5
                tf[drop_pay]=PAD; tf[drop_pay,0]=MISSING     # an empty payload is MISSING, never all-PAD
                out=model(xf,tf)
                aux=model(x,t)                                # intact inputs for auxiliary supervision
                loss=(F.binary_cross_entropy_with_logits(out['logits'],y)
                      +AUX_IMG*F.binary_cross_entropy_with_logits(aux['image_logits'],y)
                      +AUX_PAY*F.binary_cross_entropy_with_logits(aux['payload_logits'],y)
                      +AUX_JOINT*F.binary_cross_entropy_with_logits(aux['joint_logits'],y))
                score_logits=aux['logits']
            else:
                out=model(x,t)
                loss=F.binary_cross_entropy_with_logits(out['logits'],y)
                score_logits=out['logits']
            if train:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        loss_sum+=float(loss.detach())*len(y)
        pred.append(torch.sigmoid(score_logits).detach().float().cpu()); truth.append(y.cpu())
    pred=torch.cat(pred).numpy(); truth=torch.cat(truth).numpy().astype(int)
    return {'loss':loss_sum/len(loader.dataset),'ap':average_precision_score(truth,pred),
            'auc':roc_auc_score(truth,pred) if len(set(truth))==2 else float('nan')}

def fit(model,kind,tag):
    seed_everything()
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    H=[]; best=(-np.inf,np.inf); patience=0; ckpt=OUT/f'best_{tag}.pt'
    for epoch in range(1,EPOCHS+1):
        st=time.time(); tr=run_epoch(model,loaders['train'],optimizer,kind)
        v1_=run_epoch(model,loaders['val'],kind=kind); v2_=run_epoch(model,loaders['val_neutral'],kind=kind)
        va={k:(v1_[k]+v2_[k])/2 for k in ('loss','ap','auc')}   # v2: mean over original and neutralised validation
        scheduler.step()
        H.append({'model':tag,'epoch':epoch,'train_loss':tr['loss'],'train_ap':tr['ap'],
                  'val_loss':va['loss'],'val_ap':va['ap'],'val_auc':va['auc'],
                  'val_ap_orig':v1_['ap'],'val_ap_neutral':v2_['ap'],'val_auc_neutral':v2_['auc'],'seconds':time.time()-st})
        better=va['ap']>best[0]+1e-4 or (abs(va['ap']-best[0])<=1e-4 and va['loss']<best[1]-1e-4)
        print(f"[{tag}] epoch {epoch:02d} | tr loss={tr['loss']:.4f} AP={tr['ap']:.4f} | "
              f"val loss={va['loss']:.4f} AP={va['ap']:.4f} (orig {v1_['ap']:.4f}, neutral {v2_['ap']:.4f}) | {time.time()-st:.0f}s{' *' if better else ''}")
        if better:
            best=(max(va['ap'],best[0]) if va['ap']>best[0]+1e-4 else best[0],va['loss']); patience=0
            torch.save({'state_dict':model.state_dict(),'config':{'img_size':IMG_SIZE,'max_bytes':MAX_BYTES,'kind':kind},
                        'epoch':epoch,'val_ap':va['ap'],'val_loss':va['loss']},ckpt)
        else:
            patience+=1
            if patience>=PATIENCE: print(f'[{tag}] early stopped.'); break
    state=torch.load(ckpt,map_location=DEVICE,weights_only=False)
    model.load_state_dict(state['state_dict'])
    print(f"[{tag}] restored epoch {state['epoch']} (val AP {state['val_ap']:.4f}, val loss {state['val_loss']:.4f})")
    return pd.DataFrame(H)

MODELS={}
seed_everything(); MODELS['QR-FuseX']=QRFuseX().to(DEVICE)
hist_fusion=fit(MODELS['QR-FuseX'],'fusion','qrfusex')
seed_everything(); MODELS['Standalone image CNN']=UniModal('image').to(DEVICE)
hist_img=fit(MODELS['Standalone image CNN'],'image','image_only')
seed_everything(); MODELS['Standalone payload Transformer']=UniModal('payload').to(DEVICE)
hist_pay=fit(MODELS['Standalone payload Transformer'],'payload','payload_only')
model=MODELS['QR-FuseX']
history=pd.concat([hist_fusion,hist_img,hist_pay],ignore_index=True)
history.to_csv(OUT/'training_history.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(12,4))
for tag,h in history.groupby('model'):
    ax[0].plot(h.epoch,h.train_loss,'--',label=f'{tag} train'); ax[0].plot(h.epoch,h.val_loss,label=f'{tag} val')
    ax[1].plot(h.epoch,h.val_ap_neutral,label=f'{tag} neutral val')
ax[0].set_title('Loss (fusion train loss includes auxiliary terms)'); ax[0].set_xlabel('epoch'); ax[0].legend(fontsize=7)
ax[1].set_title('Neutralised-validation average precision'); ax[1].set_xlabel('epoch'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT/'training_curves.png',dpi=150); plt.show()
''')

md(r'''
## 9. Thresholds selected on validation ONLY (original + neutralised val) — one per model
Each model's threshold maximises its own validation F1. With saturated validation scores, many thresholds tie at the maximum; we take the **median of the tied thresholds** instead of the lowest one, so the decision boundary is not placed right at the edge of the positive scores. Applying the fusion threshold to differently calibrated branch heads (as the first draft did) would bias the F1 comparison.
''')
code(r'''
@torch.no_grad()
def predict(net,split,mode='fusion',corrupt=None):
    dl=DataLoader(QRDataset(frames[split],IMGS[split],train=False),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    net.eval(); out_p=np.empty(len(frames[split]),dtype=np.float64); gates=[]
    for x,t,y,idx in dl:
        x=x.to(DEVICE);t=t.to(DEVICE)
        if corrupt=='no_payload': t=torch.full_like(t,PAD); t[:,0]=MISSING
        elif corrupt=='blank_image': x=torch.full_like(x,.5)
        elif corrupt=='blur_image': x=F.avg_pool2d(x,kernel_size=7,stride=1,padding=3,count_include_pad=False)
        o=net(x,t,mode=mode)
        out_p[idx.numpy()]=torch.sigmoid(o['logits']).float().cpu().numpy()
        if 'gates' in o: gates.append(o['gates'].float().cpu().numpy())
    return (out_p,np.concatenate(gates)) if gates else out_p

def select_threshold(y,p):
    pr,rc,ths=precision_recall_curve(y,p)
    f1s=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
    if not len(ths): return .5
    best=np.flatnonzero(f1s>=f1s.max()-1e-9)
    return float(np.median(ths[best]))
def select_threshold_multi(pairs):
    # v2: maximise the MEAN F1 over several validation sets (original + neutralised); median of tied thresholds
    cand=np.unique(np.concatenate([np.quantile(p,np.linspace(0,1,2001)) for _,p in pairs]+[np.array([.5])]))
    f1m=np.array([np.mean([f1_score(y,p>=t,zero_division=0) for y,p in pairs]) for t in cand])
    best=np.flatnonzero(f1m>=f1m.max()-1e-9)
    return float(np.median(cand[best]))

def unwrap(v): return v[0] if isinstance(v,tuple) else v
# name -> (scorer(split) -> probabilities)
SCORERS={
    'QR-FuseX (cross-attention + gate)':lambda s: unwrap(predict(MODELS['QR-FuseX'],s,'fusion')),
    'QR-FuseX image head (joint-trained)':lambda s: predict(MODELS['QR-FuseX'],s,'image'),
    'QR-FuseX payload head (joint-trained)':lambda s: predict(MODELS['QR-FuseX'],s,'payload'),
    'Standalone image CNN':lambda s: predict(MODELS['Standalone image CNN'],s),
    'Standalone payload Transformer':lambda s: predict(MODELS['Standalone payload Transformer'],s),
    'Char n-gram LR (shortcut baseline)':lambda s: SHORTCUTS['Char n-gram LR'](frames[s].payload),
}
VAL_PROBS={k:f('val') for k,f in SCORERS.items()}; VALN_PROBS={k:f('val_neutral') for k,f in SCORERS.items()}
yval=frames['val'].y.to_numpy(); yvaln=frames['val_neutral'].y.to_numpy()
THRESHOLDS={k:select_threshold_multi([(yval,VAL_PROBS[k]),(yvaln,VALN_PROBS[k])]) for k in VAL_PROBS}
THRESHOLD=THRESHOLDS['QR-FuseX (cross-attention + gate)']
val_ap=lambda k:(average_precision_score(yval,VAL_PROBS[k])+average_precision_score(yvaln,VALN_PROBS[k]))/2
val_f1=lambda k:(f1_score(yval,VAL_PROBS[k]>=THRESHOLDS[k])+f1_score(yvaln,VALN_PROBS[k]>=THRESHOLDS[k]))/2
display(pd.DataFrame({'val_AP':{k:average_precision_score(yval,p) for k,p in VAL_PROBS.items()},
                      'val_neutral_AP':{k:average_precision_score(yvaln,p) for k,p in VALN_PROBS.items()},
                      'val_F1@thr':{k:f1_score(yval,p>=THRESHOLDS[k]) for k,p in VAL_PROBS.items()},
                      'val_neutral_F1@thr':{k:f1_score(yvaln,p>=THRESHOLDS[k]) for k,p in VALN_PROBS.items()},
                      'threshold':THRESHOLDS}).round(4))
# Best standalone unimodal baseline is chosen on VALIDATION (mean AP, then mean F1), not on test.
UNI=['Standalone image CNN','Standalone payload Transformer']
BEST_UNI=max(UNI,key=lambda k:(round(val_ap(k),4),val_f1(k)))
print('Best standalone unimodal model (chosen on validation):',BEST_UNI)
with open(OUT/'evaluation_config.json','w') as f:
    json.dump({'thresholds':THRESHOLDS,'best_unimodal':BEST_UNI,'seed':SEED,'img_size':IMG_SIZE,'max_bytes':MAX_BYTES,
               'label_positive':'malicious','selection':'max mean F1 over original+neutralised val (median of ties), per model',
               'version':'v2','aug_p':AUG_P,'aux_weights':[AUX_IMG,AUX_PAY,AUX_JOINT]},f,indent=2)
''')

md(r'''
## 10. Locked test metrics: original test split and artifact-neutralised test split
Metrics: accuracy, balanced accuracy, precision, recall (fraud sensitivity), specificity, F1, AUROC, AP, Brier, confusion counts. Each model uses its own validation threshold. Robustness rows (missing payload, blank or blurred image) use the fusion threshold, because they are the same model under degraded input.
''')
code(r'''
def metrics(y,p,t):
    yp=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,yp,labels=[0,1]).ravel()
    two=len(np.unique(y))==2
    return {'n':len(y),'accuracy':accuracy_score(y,yp),'balanced_accuracy':balanced_accuracy_score(y,yp),
            'precision':precision_score(y,yp,zero_division=0),'recall_fraud':recall_score(y,yp,zero_division=0),
            'specificity':tn/max(tn+fp,1),'f1':f1_score(y,yp,zero_division=0),
            'roc_auc':roc_auc_score(y,p) if two else np.nan,
            'average_precision':average_precision_score(y,p) if two else np.nan,
            'brier':brier_score_loss(y,p),'threshold':t,'FP':int(fp),'FN':int(fn),'TP':int(tp),'TN':int(tn)}
Y={s:frames[s].y.to_numpy() for s in ('test','neutral')}
PRED={s:{k:f(s) for k,f in SCORERS.items()} for s in ('test','neutral')}
FUS='QR-FuseX (cross-attention + gate)'
ROBUST={'Fusion / payload missing':'no_payload','Fusion / image blank':'blank_image','Fusion / image blurred':'blur_image'}
for k,c in ROBUST.items():
    PRED['test'][k]=unwrap(predict(MODELS['QR-FuseX'],'test','fusion',c))
tables=[]
for s,label in (('test','original test'),('neutral','neutralised test')):
    tab=pd.DataFrame({k:metrics(Y[s],p,THRESHOLDS.get(k,THRESHOLD)) for k,p in PRED[s].items()}).T
    tab.insert(0,'test_set',label); tables.append(tab)
results=pd.concat(tables); results.to_csv(OUT/'test_metrics.csv')
show=['test_set','accuracy','precision','recall_fraud','specificity','f1','roc_auc','average_precision','brier','threshold']
display(results[show].astype({c:float for c in show[1:]}).round(4))
for s in ('test','neutral'):
    d_f1=results.loc[results.test_set.str.startswith('original' if s=='test' else 'neutral')]
    f=d_f1.loc[FUS]; b=d_f1.loc[BEST_UNI]
    print(f"[{s}] ΔF1 = F1(fusion) − F1({BEST_UNI}) = {f.f1-b.f1:+.4f} | ΔAP = {f.average_precision-b.average_precision:+.4f}")
print(classification_report(Y['test'],PRED['test'][FUS]>=THRESHOLD,target_names=['Benign','Malicious'],zero_division=0,digits=4))
''')
code(r'''
fig,axs=plt.subplots(2,3,figsize=(18,10))
for row,(s,label) in enumerate((('test','Original test'),('neutral','Neutralised test'))):
    p=PRED[s][FUS]; yy=Y[s]
    ConfusionMatrixDisplay.from_predictions(yy,p>=THRESHOLD,display_labels=['Benign','Malicious'],ax=axs[row,0],colorbar=False)
    axs[row,0].set_title(f'{label}: QR-FuseX confusion matrix')
    for name in [FUS,'Standalone image CNN','Standalone payload Transformer','Char n-gram LR (shortcut baseline)']:
        fpr,tpr,_=roc_curve(yy,PRED[s][name]); axs[row,1].plot(fpr,tpr,label=f'{name} ({roc_auc_score(yy,PRED[s][name]):.3f})')
    axs[row,1].plot([0,1],[0,1],':',color='gray'); axs[row,1].set_title(f'{label}: ROC'); axs[row,1].set_xlabel('FPR'); axs[row,1].set_ylabel('TPR'); axs[row,1].legend(fontsize=7)
    bins=np.linspace(0,1,11); k=np.clip(np.digitize(p,bins)-1,0,9)
    obs=[yy[k==j].mean() if (k==j).any() else np.nan for j in range(10)]
    avg=[p[k==j].mean() if (k==j).any() else np.nan for j in range(10)]
    axs[row,2].plot([0,1],[0,1],'--',color='gray'); axs[row,2].plot(avg,obs,'o-'); axs[row,2].set_xlim(0,1); axs[row,2].set_ylim(0,1)
    axs[row,2].set_xlabel('Predicted fraud probability'); axs[row,2].set_ylabel('Observed malicious rate'); axs[row,2].set_title(f'{label}: reliability (10 bins)')
plt.tight_layout(); plt.savefig(OUT/'test_diagnostics.png',dpi=150); plt.show()
''')

md(r'''
## 11. Source-group bootstrap confidence intervals
Groups (benign/malicious pairs) are resampled, not images. Reported: fusion accuracy, fraud recall, AP, and **ΔF1 / ΔAP vs the best standalone unimodal model**, where "best" was fixed on validation (Section 9), so the delta is not inflated by picking the winner on test.
''')
code(r'''
def group_bootstrap(s,B=500):
    fr=frames[s]; groups=fr.source_group.to_numpy(); yy=Y[s]
    uniq=np.unique(groups); idx_by={g:np.flatnonzero(groups==g) for g in uniq}
    rg=np.random.default_rng(SEED+21); rows=[]
    pf=PRED[s][FUS]; pb=PRED[s][BEST_UNI]; tf=THRESHOLD; tb=THRESHOLDS[BEST_UNI]
    for _ in tqdm(range(B),desc=f'Group bootstrap [{s}]',leave=False):
        ids=np.concatenate([idx_by[g] for g in rg.choice(uniq,size=len(uniq),replace=True)])
        y_=yy[ids]
        if len(np.unique(y_))<2: continue
        f_,b_=pf[ids],pb[ids]
        rows.append({'fusion_accuracy':accuracy_score(y_,f_>=tf),'fusion_recall_fraud':recall_score(y_,f_>=tf,zero_division=0),
                     'fusion_AP':average_precision_score(y_,f_),
                     'delta_F1_vs_best_unimodal':f1_score(y_,f_>=tf)-f1_score(y_,b_>=tb),
                     'delta_AP_vs_best_unimodal':average_precision_score(y_,f_)-average_precision_score(y_,b_)})
    ci=pd.DataFrame(rows).quantile([.025,.5,.975]).T; ci.columns=['lower_95','median','upper_95']
    return ci
CI={s:group_bootstrap(s) for s in ('test','neutral')}
ci=pd.concat(CI,names=['test_set']); display(ci.round(4)); ci.to_csv(OUT/'group_bootstrap_ci.csv')
print('Best unimodal comparator:',BEST_UNI)
''')

md(r'''
## 12. Slices, errors and shortcut checks
`attack_type` and `provider_family` are used **only here, for held-out evaluation**. On the neutralised set, `payment_redirection` positives are valid codes for a different real-looking account and are expected to be missed by any QR-only model.
''')
code(r'''
for s,label in (('test','ORIGINAL TEST'),('neutral','NEUTRALISED TEST')):
    v=frames[s][['image_id','source_group','y','attack_type','provider_family','decoded']].copy()
    for name in [FUS,BEST_UNI,'Char n-gram LR (shortcut baseline)']:
        v[name]=(PRED[s][name]>=THRESHOLDS[name]).astype(int)
    print(f'--- {label}: fraud recall by attack type (malicious only)')
    display(v[v.y.eq(1)].groupby('attack_type')[[FUS,BEST_UNI,'Char n-gram LR (shortcut baseline)']].mean().round(4)
            .assign(n=v[v.y.eq(1)].groupby('attack_type').size()))
    print(f'--- {label}: QR-FuseX by provider family')
    v['score']=PRED[s][FUS]
    display(pd.DataFrame([{'provider_family':n,**metrics(g.y.to_numpy(),g.score.to_numpy(),THRESHOLD)} for n,g in v.groupby('provider_family')])
            [['provider_family','n','accuracy','recall_fraud','specificity','f1','roc_auc']].round(4))
    if s=='test':
        print('Decoder coverage by class:'); display(pd.crosstab(v.y,v.decoded,normalize='index'))
    v['pred']=(v.score>=THRESHOLD).astype(int); v['error']=v.y.ne(v.pred)
    print(f'--- {label}: most confident errors (identifiers only; payloads never exported)')
    display(v[v.error].assign(conf=lambda d:(d.score-.5).abs()).sort_values('conf',ascending=False)
            [['image_id','y','pred','score','attack_type','provider_family']].head(10))
    v.drop(columns=['error']).to_csv(OUT/f'{s}_predictions_no_payload.csv',index=False)
''')

md(r'''
## 13. Gating behaviour
Gate weights are a **diagnostic**, not a causal explanation; the modality-removal rows in Section 10 are the stronger evidence of what each view contributes.
''')
code(r'''
fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True)
for ax,(s,label) in zip(axs,(('test','Original test'),('neutral','Neutralised test'))):
    _,g=predict(MODELS['QR-FuseX'],s,'fusion'); yy=Y[s]
    print(f'[{label}] mean [image, payload, joint] gate:',g.mean(0).round(3),
          '| benign:',g[yy==0].mean(0).round(3),'| malicious:',g[yy==1].mean(0).round(3))
    w=.38; xs=np.arange(3)
    ax.bar(xs-w/2,g[yy==0].mean(0),w,label='benign'); ax.bar(xs+w/2,g[yy==1].mean(0),w,label='malicious')
    ax.set_xticks(xs,['Image','Payload','Joint']); ax.set_ylim(0,1); ax.set_title(f'{label}: mean gate weight'); ax.legend()
axs[0].set_ylabel('Mean fusion weight'); plt.tight_layout(); plt.savefig(OUT/'gate_weights.png',dpi=150); plt.show()
''')

md(r'''
## 14. Single QR image inference helper
A risk score is a **research classifier output**, not verification that the payee is genuine: an attacker can generate a clean, valid QR for their own account (exactly the neutralised `payment_redirection` case). Payee verification needs trusted external data (authenticated merchant directory, payment-app confirmation).
''')
code(r'''
@torch.no_grad()
def predict_qr_file(path):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im is None: raise ValueError('Unreadable image')
    payload=decode_array(im)
    x=torch.from_numpy(to_model_res(im).astype(np.float32)/255.).view(1,1,IMG_SIZE,IMG_SIZE).to(DEVICE)
    t=torch.from_numpy(encode_payload(payload)).unsqueeze(0).to(DEVICE)
    m=MODELS['QR-FuseX']; m.eval(); o=m(x,t)
    score=float(o['logits'].sigmoid().item())
    return {'fraud_score':round(score,5),'predicted_class':'malicious' if score>=THRESHOLD else 'benign',
            'decoded':bool(payload),'threshold':round(THRESHOLD,5),
            'gates[image,payload,joint]':[round(float(v),3) for v in o['gates'][0]],
            'caution':'Research-only synthetic-data classifier. Not verified merchant identity.'}
print(predict_qr_file(frames['test'].image_path.iloc[0]))
''')

md(r'''
## 15. Review notes: what was changed and why
| # | Issue in the first draft | Effect | Fix |
|---|---|---|---|
| 1 | `MAX_BYTES=192`, payload silently truncated | 62% of payloads cut (MTB, Nagad and DBBL are 214–344 bytes), dropping trailing fields (62.xx, 88, CRC) that redirection attacks modify | `MAX_BYTES=384` plus an assertion that nothing is truncated; batches trimmed to the longest sequence |
| 2 | `IMG_SIZE=96` | QR v11 has 69 modules (with quiet zone), so 96 px is 1.39 px/module and aliases the code. "The image adds little" could then be a resolution artifact | 138 px = exactly 2 px/module (690 px source, 5:1 INTER_AREA) |
| 3 | Image tokens had no positional encoding | Cross-attention over keys is permutation-invariant, so payload queries could not tell where a visual pattern sits | Learned positional embedding on the 9×9 grid |
| 4 | Unimodal comparison used heads of the *jointly trained* network | Shared encoders also get fusion gradients, so this is not a valid "image-only / payload-only" baseline for ΔF1 | Separately trained standalone image and payload models, same budget and selection rule |
| 5 | One fusion threshold applied to every model | Branch heads are calibrated differently, so their F1 and recall were biased | Per-model validation threshold (median of ties at max F1) |
| 6 | "Validation loss as tiebreaker" stated but not implemented | Val AP saturates at 1.0, so the first saturating epoch was kept and patience ran out | Implemented: AP first, val loss on ties |
| 7 | Bootstrap ΔAP used `max` of the two branches per resample | Picking the winner on test biases Δ downward and is not the planned ΔF1 | Comparator fixed on validation; ΔF1 and ΔAP both reported |
| 8 | Original test set only | Generator sentinels make every payload model ≈ perfect, so fusion vs. payload cannot be distinguished | Shortcut baselines + artifact-neutralised test set (evaluation only) |
| 9 | Train AP computed on modality-dropped inputs | Not comparable with val AP | Train AP from intact-input forward pass |
| 10 | `DataLoader(num_workers=2)` with a notebook-defined `Dataset`; reading 690 px PNGs every step | Fails under macOS `spawn` (class not importable in workers) and is I/O bound | Images pre-cached once at model resolution in RAM; `num_workers=0`; CUDA / MPS / CPU device selection |
| 11 | Minor: `re` shadowed by the PR-curve recall variable, dead `DECODE_CACHE` assignment, unused `hashlib`, `copy` | Fragile on re-run | Cleaned up |

**Still true after the fixes (say this in the viva):** the image is a deterministic rendering of the payload, so a positive Δ for fusion means a *better representation or optimisation*, not independent evidence. On the neutralised set, redirection to a valid account is invisible to any QR-only model. Results are from one seed; run additional seeds before claiming a significant difference.
''')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "QR-FuseX (.venv)", "language": "python", "name": "qrfusex"},
               "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1], len(cells), 'cells')
