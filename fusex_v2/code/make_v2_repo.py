"""Derive the FuseX v2 notebook that consumes the FINAL dataset from the repo pipeline.
Model, training, selection and evaluation code is unchanged; only data preparation is replaced
by a loader. Usage: python make_v2_repo.py build_nb_v2.py build_nb_v2_repo.py"""
import sys
L=open(sys.argv[1]).read().split('\n')
def find(prefix):
    idx=[i for i,l in enumerate(L) if l.startswith(prefix)]; assert len(idx)==1,(prefix,idx); return idx[0]
a=find("## 1. Load metadata")-1; b=find("## 4. Shortcut audit")-1
c=find("## 5. Artifact-neutralised test set")-1; d=find("## 6. Byte tokens")-1
assert L[a]=="md(r'''" and L[b]=="md(r'''" and L[c]=="md(r'''" and L[d]=="md(r'''"
shortcut=L[b:c]
NEW1=r"""md(r'''
## 1. Load the FINAL dataset produced by the team's GitHub data pipeline
Data preparation is **not** done in this notebook. It is done once by `data_pipeline/run_pipeline.py`, which runs the finalised GitHub implementation (`src/qrfraud/data.py`, commit `f31d538`): decode every QR with zxing-cpp, drop undecodable codes, map labels, group each malicious code with its benign twin, stratified pair split (70/15/15 by attack type × provider, seed 0), cache images (690 px → 138 px, INTER_AREA), and neutralise with `build_banglaqr_neutral` (test split = original repo call; the same function on val and on train URL-injection rows). `data_pipeline/validate_and_finalise.py` then checks the outputs (59 checks) and writes `data/final/banglaqr_fusex_v2/`. This cell refuses to run if any check failed.

Column names from the repo manifest are mapped to the names used below (`label→y`, `group→source_group`, `provider→provider_family`, `image_name→image_id`); no values change.
''')
code(r'''
import zxingcpp
FINAL=Path(os.environ.get('QRF_FINAL',Path.cwd()/'data'/'final'/'banglaqr_fusex_v2'))
RAW_REPO=Path(os.environ.get('QRF_RAW_REPO',Path.cwd()/'data'/'raw'/'banglaqr'))
VALIDATION=json.load(open(FINAL/'validation_report.json'))
_failed=[k for k,v in VALIDATION['checks'].items() if not k.startswith('_') and not v['ok']]
assert not _failed, f'final dataset failed validation: {_failed}'
assert VALIDATION['img_size']==IMG_SIZE, 'image cache resolution does not match IMG_SIZE'
print('Final dataset:',FINAL,'|',VALIDATION['source'],'|',sum(1 for k in VALIDATION['checks'] if not k.startswith('_')),'validation checks passed')

def _std(m):
    m=m.rename(columns={'label':'y','group':'source_group','provider':'provider_family','image_name':'image_id'}).reset_index(drop=True)
    m['decoded']=m.payload.str.len().gt(0)
    return m
df=_std(pd.read_parquet(FINAL/'clean.parquet'))
df['image_path']=[str(RAW_REPO/('malicious' if y else 'benign')/f'{i}.png') for i,y in zip(df.image_id,df.y)]
ALL_IMAGES=np.load(FINAL/'clean_images.npy')
assert ALL_IMAGES.shape==(len(df),IMG_SIZE,IMG_SIZE) and ALL_IMAGES.dtype==np.uint8
assert df.groupby('source_group').split.nunique().max()==1
nbytes=df.payload.map(lambda s: len(s.encode('utf-8'))); assert nbytes.max()<=MAX_BYTES
print(pd.crosstab(df.split,df.y,margins=True)); print('Payload bytes: max',nbytes.max(),'| mean',round(nbytes.mean(),1))

def to_model_res(img): return cv2.resize(img,(IMG_SIZE,IMG_SIZE),interpolation=cv2.INTER_AREA)
def decode_array(img):
    try:
        for res in zxingcpp.read_barcodes(img):
            if getattr(res,'text',''): return res.text
    except Exception: pass
    return ''
''')
"""
NEW5=r"""md(r'''
## 5. Neutralised sets (from the final dataset; produced by the repo's `build_banglaqr_neutral`)
* **test** (evaluation only): original repo behaviour — URL injection: field `26.00` → real malicious URL from the Kaggle URL list; redirection: every attack-changed field → same field of a random train-split benign merchant of the same provider; CRC recomputed; QR re-rendered (v11/M/10/4) and decoded back.
* **val** (model and threshold selection) and **train URL-injection rows** (augmentation, swapped in with probability `AUG_P`): the same function, with URL hosts disjoint from the test hosts (checked during validation).
''')
code(r'''
cols=['image_id','source_group','y','attack_type','provider_family','payload','decoded','image_path']
_nt=_std(pd.read_parquet(FINAL/'neutral_test.parquet')); _nt_img=np.load(FINAL/'neutral_test_images.npy')
_nt['image_path']=np.where(_nt.y.eq(0),[str(RAW_REPO/'benign'/f'{i}.png') for i in _nt.image_id],'')
_nt.loc[_nt.y.eq(1),'image_id']=_nt.loc[_nt.y.eq(1),'image_id']+'_neutral'
_o=np.argsort(_nt.y.to_numpy(),kind='stable')            # benign rows first, as in earlier versions
neutral_df=_nt.iloc[_o][cols].reset_index(drop=True); NEUTRAL_IMAGES=np.asarray(_nt_img)[_o]
_nv=_std(pd.read_parquet(FINAL/'neutral_val.parquet')); _nv_img=np.load(FINAL/'neutral_val_images.npy')
_nv['image_path']=''
VAL_NEUTRAL_MAL=_nv[_nv.y.eq(1)][cols].reset_index(drop=True); VAL_NEUTRAL_IMGS=np.asarray(_nv_img)[_nv.index[_nv.y.eq(1)].to_numpy()]
_ntr=_std(pd.read_parquet(FINAL/'neutral_train.parquet')); _ntr_img=np.load(FINAL/'neutral_train_images.npy')
TRAIN_NEUTRAL=_ntr[_ntr.y.eq(1)].reset_index(drop=True); TRAIN_NEUTRAL_IMGS=np.asarray(_ntr_img)[_ntr.index[_ntr.y.eq(1)].to_numpy()]
assert set(TRAIN_NEUTRAL.attack_type)=={'provider_gui_url_injection'}
assert TRAIN_NEUTRAL.image_id.isin(set(df[df.split.eq('train')].image_id)).all()
print('Neutralised test:',neutral_df.y.value_counts().to_dict(),'| val malicious:',len(VAL_NEUTRAL_MAL),'| train variants:',len(TRAIN_NEUTRAL))
print(pd.crosstab(neutral_df.attack_type,neutral_df.y))
print('Sentinel hit-rate on neutralised test: malicious',round(np.mean([rule_score(s) for s in neutral_df[neutral_df.y.eq(1)].payload]),4),
      '| benign',round(np.mean([rule_score(s) for s in neutral_df[neutral_df.y.eq(0)].payload]),4))
display(quick_scores('Rule (sentinels)',SHORTCUTS['Rule (sentinels)'],{'neutral':neutral_df}).round(4))
display(quick_scores('Char n-gram LR',SHORTCUTS['Char n-gram LR'],{'neutral':neutral_df}).round(4))
''')
"""
out=L[:a]+NEW1.split('\n')+shortcut+NEW5.split('\n')+L[d:]
s='\n'.join(out)
def rep(x,y):
    global s
    assert s.count(x)==1,x[:60]; s=s.replace(x,y)
rep("# QR-FuseX v2: Cross-Attentive Dual-View Payment QR Fraud Detection","# QR-FuseX v2 on the repo-pipeline dataset: Cross-Attentive Dual-View Payment QR Fraud Detection")
rep("RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX_v2'/f'seed_{SEED}'","RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX_v2_repo_data'/f'seed_{SEED}'")
rep("The neutralised **test** set is constructed exactly as in v1 (identical rows, URLs and donors), so v1 and v2 test metrics are directly comparable.",
    "**Data (this run):** all data preparation and neutralisation come from the team's finalised GitHub pipeline (`src/qrfraud/data.py`), run once by `data_pipeline/run_pipeline.py` and validated by `data_pipeline/validate_and_finalise.py`; this notebook only loads `data/final/banglaqr_fusex_v2/`. That pipeline uses its own stratified pair split (seed 0), so the train/val/test membership differs from the earlier v1/v2 runs (GroupShuffleSplit, seed 42); compare across versions with that in mind.")
open(sys.argv[2],'w').write(s); print('ok')
