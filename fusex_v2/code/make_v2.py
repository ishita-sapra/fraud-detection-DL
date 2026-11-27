import sys
src=open(sys.argv[1]).read()
def rep(old,new,count=1):
    global src
    n=src.count(old)
    assert n==count, f'expected {count} got {n}: {old[:80]!r}'
    src=src.replace(old,new)

# --- title / intro
rep("**Change log versus the first draft of this notebook**",
"""**Version 2 (this notebook).** v1 results are preserved in `outputs/results_v1/`. v2 changes, all motivated by the v1 three-seed diagnostics (see Section 17):
1. *Artifact-neutralised training augmentation* (URL-injection rows of the **train** split; URLs from hosts disjoint from the test URLs), applied identically to fusion and both unimodal baselines.
2. *Neutralised validation set* (val split, train-split donors, a third disjoint URL pool); checkpoint selection uses mean AP over original + neutralised validation, thresholds maximise mean F1 over both.
3. *Equal-weight deep supervision* in QR-FuseX (image, payload and joint heads each weighted 1.0 instead of 0.2/0.2/0.1).
The neutralised **test** set is constructed exactly as in v1 (identical rows, URLs and donors), so v1 and v2 test metrics are directly comparable.

**Change log versus the first draft of this notebook**""")
rep("# QR-FuseX: Cross-Attentive Dual-View Payment QR Fraud Detection\n","# QR-FuseX v2: Cross-Attentive Dual-View Payment QR Fraud Detection\n")

# --- config
rep("RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX'\nif SEED!=42: OUT=OUT/f'seed_{SEED}'\n",
    "RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX_v2'/f'seed_{SEED}'   # v1 results live in outputs/results_v1/\n")
rep("NUM_WORKERS=0      #",
"""# v2: probability that a train URL-injection row is swapped for its neutralised variant in a given epoch
AUG_P=float(os.environ.get('QRF_AUG_P',0.5))
# v2: auxiliary loss weights (image, payload, joint). v1 used 0.2, 0.2, 0.1.
AUX_IMG,AUX_PAY,AUX_JOINT=[float(v) for v in os.environ.get('QRF_AUX','1.0,1.0,1.0').split(',')]
NUM_WORKERS=0      #""")

# --- URL pool refactor (behaviour-preserving for the test set)
rep("""def phishing_url_pool(n,seed):
    try:
        import kagglehub
        os.environ.setdefault('KAGGLEHUB_CACHE',str(RAW/'kagglehub'))
        csv=next(Path(kagglehub.dataset_download('samahsadiq/benign-and-malicious-urls')).rglob('*.csv'))
        u=pd.read_csv(csv); u=u[u.label.eq('malicious')].url.astype(str)
        u=u[u.str.len().between(12,25)&u.str.match(r'^[\\x21-\\x7e]+$')&~u.str.contains('example',case=False)]
        u=[x if re.match(r'^https?://',x) else 'http://'+x for x in u]
        print('URL pool: Kaggle malicious URLs,',len(u),'candidates')
    except Exception as e:
        print('URL pool fallback (offline):',e)
        rng0=np.random.default_rng(seed); w=['secure','verify','pay','wallet','login','account','update','bd']
        u=[f'http://{rng0.choice(w)}-{rng0.choice(w)}{rng0.integers(10,999)}.{rng0.choice(["com","net","xyz","top"])}' for _ in range(5*n)]
    return list(np.random.default_rng(seed).choice(u,size=n,replace=len(u)<n))""",
"""def _kaggle_url_candidates():
    try:
        import kagglehub
        os.environ.setdefault('KAGGLEHUB_CACHE',str(RAW/'kagglehub'))
        csv=next(Path(kagglehub.dataset_download('samahsadiq/benign-and-malicious-urls')).rglob('*.csv'))
        u=pd.read_csv(csv); u=u[u.label.eq('malicious')].url.astype(str)
        u=u[u.str.len().between(12,25)&u.str.match(r'^[\\x21-\\x7e]+$')&~u.str.contains('example',case=False)]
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
    return list(np.random.default_rng(seed).choice(u,size=n,replace=len(u)<n))""")
rep("urls=iter(phishing_url_pool(len(mal),SPLIT_SEED))\n","urls=iter(phishing_url_pool(len(mal),SPLIT_SEED)); USED_TEST_URLS=[]\n")
rep("            new_url=next(urls)\n","            new_url=next(urls); USED_TEST_URLS.append(new_url)\n")

# --- new section 5b, inserted before section 6
rep("""md(r'''
## 6. Byte tokens + visual tensors""",
r"""md(r'''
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
## 6. Byte tokens + visual tensors""")

# --- dataset with alternative (augmented) variants
rep("""class QRDataset(Dataset):
    def __init__(self,frame,images,train=False):
        assert len(frame)==len(images)
        self.images=images; self.train=train
        self.y=frame.y.to_numpy(np.float32)
        self.tokens=np.stack([encode_payload(p) for p in frame.payload])
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        x=self.images[i].astype(np.float32)/255.""",
"""class QRDataset(Dataset):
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
        x=img.astype(np.float32)/255.""")
rep("""        return (torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0),torch.from_numpy(self.tokens[i]),""",
    """        return (torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0),torch.from_numpy(tok),""")
rep("""frames['neutral']=neutral_df; IMGS['neutral']=NEUTRAL_IMAGES
def make_loader(split,train=False,shuffle=False):
    g=torch.Generator(); g.manual_seed(SEED)
    return DataLoader(QRDataset(frames[split],IMGS[split],train=train),batch_size=BATCH_SIZE,shuffle=shuffle,
                      num_workers=NUM_WORKERS,pin_memory=(DEVICE.type=='cuda'),generator=g)
loaders={'train':make_loader('train',train=True,shuffle=True),'val':make_loader('val')}""",
"""frames['neutral']=neutral_df; IMGS['neutral']=NEUTRAL_IMAGES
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
loaders={'train':make_loader('train',train=True,shuffle=True,alt=TRAIN_ALT),'val':make_loader('val'),'val_neutral':make_loader('val_neutral')}""")

# --- loss weights
rep("""                      +.20*F.binary_cross_entropy_with_logits(aux['image_logits'],y)
                      +.20*F.binary_cross_entropy_with_logits(aux['payload_logits'],y)
                      +.10*F.binary_cross_entropy_with_logits(aux['joint_logits'],y))""",
"""                      +AUX_IMG*F.binary_cross_entropy_with_logits(aux['image_logits'],y)
                      +AUX_PAY*F.binary_cross_entropy_with_logits(aux['payload_logits'],y)
                      +AUX_JOINT*F.binary_cross_entropy_with_logits(aux['joint_logits'],y))""")

# --- fit: validation over both val sets
rep("""        va=run_epoch(model,loaders['val'],kind=kind)
        scheduler.step()
        H.append({'model':tag,'epoch':epoch,'train_loss':tr['loss'],'train_ap':tr['ap'],
                  'val_loss':va['loss'],'val_ap':va['ap'],'val_auc':va['auc'],'seconds':time.time()-st})""",
"""        v1_=run_epoch(model,loaders['val'],kind=kind); v2_=run_epoch(model,loaders['val_neutral'],kind=kind)
        va={k:(v1_[k]+v2_[k])/2 for k in ('loss','ap','auc')}   # v2: mean over original and neutralised validation
        scheduler.step()
        H.append({'model':tag,'epoch':epoch,'train_loss':tr['loss'],'train_ap':tr['ap'],
                  'val_loss':va['loss'],'val_ap':va['ap'],'val_auc':va['auc'],
                  'val_ap_orig':v1_['ap'],'val_ap_neutral':v2_['ap'],'val_auc_neutral':v2_['auc'],'seconds':time.time()-st})""")
rep("""f"val loss={va['loss']:.4f} AP={va['ap']:.4f} AUC={va['auc']:.4f} | {time.time()-st:.0f}s{' *' if better else ''}")""",
    """f"val loss={va['loss']:.4f} AP={va['ap']:.4f} (orig {v1_['ap']:.4f}, neutral {v2_['ap']:.4f}) | {time.time()-st:.0f}s{' *' if better else ''}")""")
rep("ax[1].plot(h.epoch,h.val_ap,label=f'{tag} val')","ax[1].plot(h.epoch,h.val_ap_neutral,label=f'{tag} neutral val')")
rep("ax[1].set_title('Validation average precision')","ax[1].set_title('Neutralised-validation average precision')")

# --- thresholds over both val sets
rep("""def select_threshold(y,p):
    pr,rc,ths=precision_recall_curve(y,p)
    f1s=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
    if not len(ths): return .5
    best=np.flatnonzero(f1s>=f1s.max()-1e-9)
    return float(np.median(ths[best]))""",
"""def select_threshold(y,p):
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
    return float(np.median(cand[best]))""")
rep("""VAL_PROBS={k:f('val') for k,f in SCORERS.items()}
yval=frames['val'].y.to_numpy()
THRESHOLDS={k:select_threshold(yval,p) for k,p in VAL_PROBS.items()}
THRESHOLD=THRESHOLDS['QR-FuseX (cross-attention + gate)']
display(pd.DataFrame({'val_AP':{k:average_precision_score(yval,p) for k,p in VAL_PROBS.items()},
                      'val_F1@thr':{k:f1_score(yval,p>=THRESHOLDS[k]) for k,p in VAL_PROBS.items()},
                      'threshold':THRESHOLDS}).round(4))
# Best standalone unimodal baseline is chosen on VALIDATION (AP, then F1), not on test.
UNI=['Standalone image CNN','Standalone payload Transformer']
BEST_UNI=max(UNI,key=lambda k:(round(average_precision_score(yval,VAL_PROBS[k]),4),f1_score(yval,VAL_PROBS[k]>=THRESHOLDS[k])))""",
"""VAL_PROBS={k:f('val') for k,f in SCORERS.items()}; VALN_PROBS={k:f('val_neutral') for k,f in SCORERS.items()}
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
BEST_UNI=max(UNI,key=lambda k:(round(val_ap(k),4),val_f1(k)))""")
rep("""'label_positive':'malicious','selection':'val_max_F1 (median of ties), per model'}""",
    """'label_positive':'malicious','selection':'max mean F1 over original+neutralised val (median of ties), per model',
               'version':'v2','aug_p':AUG_P,'aux_weights':[AUX_IMG,AUX_PAY,AUX_JOINT]}""")
rep("## 9. Thresholds selected on validation ONLY — one per model","## 9. Thresholds selected on validation ONLY (original + neutralised val) — one per model")
open(sys.argv[2],'w').write(src); print('ok')
