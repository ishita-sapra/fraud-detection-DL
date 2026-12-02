import pandas as pd, numpy as np, json, sys
from pathlib import Path
O=Path(sys.argv[1]); V={'v1':O/'results_v1','v2':O/'QR_FuseX_v2','abl':O/'QR_FuseX_v2_ablation_v1loss'}; seeds=[42,1,2]
KEEP={'QR-FuseX (cross-attention + gate)':'FuseX','Standalone image CNN':'Image-only','Standalone payload Transformer':'Payload-only'}
rows=[];sl=[]
for v,d in V.items():
    for s in seeds:
        m=pd.read_csv(d/f'seed_{s}'/'test_metrics.csv',index_col=0)
        m=m[m.index.isin(KEEP)]
        for k,r in m.iterrows(): rows.append({'version':v,'seed':s,'model':KEEP[k],'test_set':r.test_set,**{c:r[c] for c in ['precision','recall_fraud','f1','roc_auc','average_precision','threshold']}})
        cfg=json.load(open(d/f'seed_{s}'/'evaluation_config.json'))
        p=pd.read_csv(d/f'seed_{s}'/'neutral_predictions_no_payload.csv')
        p['fpred']=(p.score>=cfg['thresholds']['QR-FuseX (cross-attention + gate)']).astype(int)
        for a,g in p[p.y.eq(1)].groupby('attack_type'): sl.append({'version':v,'seed':s,'attack':a,'FuseX recall':g.fpred.mean()})
        sl.append({'version':v,'seed':s,'attack':'benign (FP rate)','FuseX recall':p[p.y.eq(0)].fpred.mean()})
R=pd.DataFrame(rows); R.to_csv(O/'ablation_per_seed.csv',index=False)
A=R.groupby(['test_set','model','version'])[['precision','recall_fraud','f1','roc_auc','average_precision']].agg(['mean','std']).round(4)
A.to_csv(O/'ablation_mean_std.csv'); print(A.to_string())
print(R[R.test_set.str.startswith('neutral')].pivot_table(index=['version','seed'],columns='model',values='f1').round(4).to_string())
# paired deltas FuseX - each unimodal, per version
D=[]
for (v,s,t),g in R.groupby(['version','seed','test_set']):
    g=g.set_index('model')
    for u in ('Image-only','Payload-only'):
        D.append({'version':v,'seed':s,'test_set':t,'vs':u,'dF1':g.loc['FuseX','f1']-g.loc[u,'f1'],'dAUC':g.loc['FuseX','roc_auc']-g.loc[u,'roc_auc'],'dAP':g.loc['FuseX','average_precision']-g.loc[u,'average_precision']})
D=pd.DataFrame(D); D.to_csv(O/'ablation_fusion_deltas.csv',index=False)
print(D.groupby(['test_set','version','vs'])[['dF1','dAUC','dAP']].agg(['mean','std','min','max']).round(4).to_string())
SL=pd.DataFrame(sl); print(SL.pivot_table(index=['attack'],columns='version',values='FuseX recall',aggfunc=['mean','std']).round(4).to_string())
SL.to_csv(O/'ablation_fusex_slices.csv',index=False)
for v,d in V.items():
    for s in seeds:
        c=pd.read_csv(d/f'seed_{s}'/'group_bootstrap_ci.csv'); c.columns=['test_set','stat','lo','med','hi']
        c=c[c.stat.str.startswith('delta')&c.test_set.eq('neutral')]
        print(v,s,json.load(open(d/f'seed_{s}'/'evaluation_config.json'))['best_unimodal'],c[['stat','lo','med','hi']].round(4).values.tolist())
