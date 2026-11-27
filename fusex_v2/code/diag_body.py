from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
import numpy as np
REPORT={'seed':SEED}
P={}
for split in ('val','test','neutral'):
    P[split]={k:f(split) for k,f in SCORERS.items() if 'n-gram' not in k}
    o=predict(MODELS['QR-FuseX'],split,'fusion'); P[split]['_gates']=o[1]
    for mode in ('image','payload'):
        pass
# joint logit alone
@torch.no_grad()
def joint_probs(split):
    dl=DataLoader(QRDataset(frames[split],IMGS[split]),batch_size=BATCH_SIZE)
    out=np.empty(len(frames[split]))
    for x,t,y,idx in dl:
        o=MODELS['QR-FuseX'](x.to(DEVICE),t.to(DEVICE)); out[idx.numpy()]=o['joint_logits'].sigmoid().cpu().numpy()
    return out
for s in P: P[s]['QR-FuseX joint head']=joint_probs(s)
names=[k for k in P['val'] if not k.startswith('_')]
yv=frames['val'].y.to_numpy(); yn=frames['neutral'].y.to_numpy(); att=frames['neutral'].attack_type.to_numpy()
for k in names:
    pv=P['val'][k]; pn=P['neutral'][k]; th=THRESHOLDS.get(k,select_threshold(yv,pv))
    # range of thresholds that give val F1 = max (the plateau)
    ths=np.unique(pv); f1s=[f1_score(yv,pv>=t) for t in np.quantile(ths,np.linspace(0,1,400))]
    lo_hi=[float(np.max(pv[yv==0])),float(np.min(pv[yv==1]))]
    grid=np.linspace(0.01,0.99,99); fn=[f1_score(yn,pn>=t) for t in grid]
    q=lambda a:[float(x) for x in np.quantile(a,[.05,.25,.5,.75,.95])]
    REPORT[k]={'val_threshold':th,'val_max_benign':lo_hi[0],'val_min_malicious':lo_hi[1],
      'neutral_auc':roc_auc_score(yn,pn),'neutral_ap':average_precision_score(yn,pn),
      'neutral_f1_at_val_thr':f1_score(yn,pn>=th),
      'neutral_oracle_f1':max(fn),'neutral_oracle_thr':float(grid[int(np.argmax(fn))]),
      'neutral_f1_at_0.5':f1_score(yn,pn>=.5),
      'q_benign':q(pn[yn==0]),'q_url':q(pn[att=='provider_gui_url_injection']),'q_redir':q(pn[att=='payment_redirection']),
      'frac_val_saturated(<1e-3 or >1-1e-3)':float(np.mean((pv<1e-3)|(pv>1-1e-3))),
      'url_auc_vs_benign':roc_auc_score(np.r_[np.zeros((yn==0).sum()),np.ones((att=='provider_gui_url_injection').sum())],np.r_[pn[yn==0],pn[att=='provider_gui_url_injection']]),
      'redir_auc_vs_benign':roc_auc_score(np.r_[np.zeros((yn==0).sum()),np.ones((att=='payment_redirection').sum())],np.r_[pn[yn==0],pn[att=='payment_redirection']]),
    }
g=P['neutral']['_gates']; REPORT['gates_neutral_mean[img,pay,joint]']={'benign':g[yn==0].mean(0).tolist(),'url':g[att=='provider_gui_url_injection'].mean(0).tolist(),'redir':g[att=='payment_redirection'].mean(0).tolist()}
# correlation between modality scores on neutral (are they redundant?)
from scipy.stats import spearmanr
REPORT['spearman_neutral_img_vs_pay_standalone']=float(spearmanr(P['neutral']['Standalone image CNN'],P['neutral']['Standalone payload Transformer']).correlation)
REPORT['avg_ens_neutral_auc']=roc_auc_score(yn,(P['neutral']['Standalone image CNN']+P['neutral']['Standalone payload Transformer'])/2)
np.savez_compressed(str(OUT/'diag_probs.npz'),**{f'{s}|{k}':v for s in P for k,v in P[s].items()})
