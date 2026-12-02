import pandas as pd, json, sys
from pathlib import Path
O=Path(sys.argv[1]); dirs={42:O/'seed_42',1:O/'seed_1',2:O/'seed_2'}
M=[];C=[];B=[]
for s,d in dirs.items():
    m=pd.read_csv(d/'test_metrics.csv',index_col=0); m['seed']=s; M.append(m)
    c=pd.read_csv(d/'group_bootstrap_ci.csv'); c.columns=['test_set','stat','lo','med','hi']; c['seed']=s; C.append(c)
    B.append({'seed':s,'best_unimodal':json.load(open(d/'evaluation_config.json'))['best_unimodal']})
M=pd.concat(M); M['model']=M.index
keep=['QR-FuseX (cross-attention + gate)','Standalone image CNN','Standalone payload Transformer','Char n-gram LR (shortcut baseline)']
M=M[M.model.isin(keep)]
agg=M.groupby(['test_set','model'])[['f1','recall_fraud','roc_auc','average_precision']].agg(['mean','std']).round(4)
print(agg.to_string()); agg.to_csv(O/'multiseed_metrics_mean_std.csv')
# per-seed fusion minus each standalone model (paired by seed)
rows=[]
for (ts,s),g in M.groupby(['test_set','seed']):
    g=g.set_index('model'); f=g.loc[keep[0]]
    for u in keep[1:3]:
        rows.append({'test_set':ts,'seed':s,'vs':u,'dF1':f.f1-g.loc[u].f1,'dAUC':f.roc_auc-g.loc[u].roc_auc,'dAP':f.average_precision-g.loc[u].average_precision})
D=pd.DataFrame(rows); print(D.round(4).to_string())
Ds=D.groupby(['test_set','vs'])[['dF1','dAUC','dAP']].agg(['mean','std','min','max']).round(4); print(Ds.to_string())
Ds.to_csv(O/'multiseed_fusion_deltas.csv'); D.to_csv(O/'multiseed_fusion_deltas_per_seed.csv',index=False)
C=pd.concat(C); C=C[C.stat.str.startswith('delta')]; print(C.round(4).to_string(index=False)); print(pd.DataFrame(B))
C.to_csv(O/'multiseed_bootstrap_ci.csv',index=False)
