import json,sys,re
def patch(t):
    t=t.replace("RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX'; OUT.mkdir(parents=True,exist_ok=True)\nCACHE.mkdir(parents=True,exist_ok=True)\n\nSEED=42\n",
      "SEED=int(os.environ.get('QRF_SEED',42))   # model-init / training seed (vary for multi-seed runs)\nSPLIT_SEED=42                             # data split + neutralised test set stay fixed across seeds\n"
      "RAW=BASE/'raw'; OUT=BASE/'outputs'/'QR_FuseX'\nif SEED!=42: OUT=OUT/f'seed_{SEED}'\nOUT.mkdir(parents=True,exist_ok=True)\nCACHE.mkdir(parents=True,exist_ok=True)\n\n")
    t=t.replace("test_size=.30,random_state=SEED)","test_size=.30,random_state=SPLIT_SEED)")
    t=t.replace("test_size=.5,random_state=SEED+1)","test_size=.5,random_state=SPLIT_SEED+1)")
    t=t.replace("sample(200,random_state=SEED)","sample(200,random_state=SPLIT_SEED)")
    t=t.replace("rng=np.random.default_rng(SEED)","rng=np.random.default_rng(SPLIT_SEED)")
    t=t.replace("phishing_url_pool(len(mal),SEED)","phishing_url_pool(len(mal),SPLIT_SEED)")
    return t
p=sys.argv[1]
if p.endswith('.ipynb'):
    nb=json.load(open(p)); n=0
    for c in nb['cells']:
        s=''.join(c['source']); s2=patch(s)
        if s2!=s: c['source']=s2; n+=1
    json.dump(nb,open(p,'w'),indent=1,ensure_ascii=False); print(p,'cells changed',n)
else:
    s=open(p).read(); s2=patch(s); open(p,'w').write(s2); print(p,'changed',s!=s2)
