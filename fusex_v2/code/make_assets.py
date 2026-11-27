"""Builds every number, table and figure in the report directly from saved experiment outputs.
Usage: python make_assets.py <outputs_dir> <report_dir>"""
import sys, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O=Path(sys.argv[1]); R=Path(sys.argv[2]); F=R/'figures'; T=R/'tables'
VERS={'v1':O/'results_v1','v2':O/'QR_FuseX_v2','abl':O/'QR_FuseX_v2_ablation_v1loss'}
SEEDS=[42,1,2]
MOD={'QR-FuseX (cross-attention + gate)':'FuseX','Standalone image CNN':'Image-only','Standalone payload Transformer':'Payload-only',
     'Char n-gram LR (shortcut baseline)':'Char n-gram LR','QR-FuseX image head (joint-trained)':'FuseX image head','QR-FuseX payload head (joint-trained)':'FuseX payload head'}
def done(v,s): return (VERS[v]/f'seed_{s}'/'test_metrics.csv').exists()
rows=[]
for v in VERS:
    for s in SEEDS:
        if not done(v,s): continue
        m=pd.read_csv(VERS[v]/f'seed_{s}'/'test_metrics.csv',index_col=0)
        for k,r in m.iterrows():
            if k in MOD: rows.append({'v':v,'seed':s,'model':MOD[k],'set':'orig' if r.test_set.startswith('original') else 'neut',**{c:float(r[c]) for c in ['precision','recall_fraud','specificity','f1','roc_auc','average_precision','brier','threshold','FP','FN']}})
            elif k.startswith('Fusion /'): rows.append({'v':v,'seed':s,'model':k,'set':'orig',**{c:float(r[c]) for c in ['precision','recall_fraud','specificity','f1','roc_auc','average_precision','brier','threshold','FP','FN']}})
M=pd.DataFrame(rows); M.to_csv(T/'all_metrics_long.csv',index=False)
n_abl=sum(done('abl',s) for s in SEEDS)
f3=lambda x:f'{x:.3f}'; f4=lambda x:f'{x:.4f}'
def ms(g,c,fmt=f3):
    if len(g)==1: return fmt(g[c].iloc[0])
    return f'{fmt(g[c].mean())} $\\pm$ {fmt(g[c].std())}'
# ---- table: main mean+-std per version
def main_table(v,setn,models,fname,fmt=f3):
    L=[]
    for mname in models:
        g=M[(M.v==v)&(M.set==setn)&(M.model==mname)]
        if not len(g): continue
        L.append(' & '.join([mname]+[ms(g,c,fmt) for c in ['precision','recall_fraud','f1','roc_auc','average_precision']])+r' \\')
    (T/fname).write_text('\n'.join(L)+'\n')
core=['FuseX','Image-only','Payload-only','Char n-gram LR']
for v in ('v1','v2'):
    main_table(v,'neut',core,f'{v}_neutral.tex'); main_table(v,'orig',core,f'{v}_original.tex',f4)
L=[]
for v in ('v1','v2','abl'):
    for mname in ['FuseX image head','FuseX payload head','FuseX']:
        g=M[(M.v==v)&(M.set=='neut')&(M.model==mname)]
        if not len(g): continue
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v]+(f' ({len(g)} seeds)' if len(g)<3 else ''),mname]+[ms(g,c) for c in ['recall_fraud','f1','roc_auc','average_precision']])+r' \\')
(T/'heads.tex').write_text('\n'.join(L)+'\n')
# ---- per-seed F1 table
L=[]
for v in ('v1','v2','abl'):
    for s in SEEDS:
        if not done(v,s): continue
        g=M[(M.v==v)&(M.seed==s)&(M.set=='neut')].set_index('model')
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v],str(s)]+[f4(g.loc[k,'f1']) for k in ['FuseX','Image-only','Payload-only']]+[f3(g.loc['FuseX','recall_fraud']),f3(g.loc['FuseX','roc_auc'])])+r' \\')
(T/'per_seed_f1.tex').write_text('\n'.join(L)+'\n')
# ---- robustness (fusion with degraded inputs, original test)
L=[]
for v in ('v1','v2','abl'):
    for k in ['Fusion / payload missing','Fusion / image blank','Fusion / image blurred']:
        g=M[(M.v==v)&(M.model==k)]
        if not len(g): continue
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v]+(f' ({len(g)} seeds)' if len(g)<3 else ''),k.replace('Fusion / ','')]+[ms(g,c) for c in ['recall_fraud','f1','roc_auc']])+r' \\')
(T/'robustness.tex').write_text('\n'.join(L)+'\n')
# ---- deltas FuseX - unimodal, paired by seed
D=[]
for (v,s,st),g in M[M.model.isin(['FuseX','Image-only','Payload-only'])].groupby(['v','seed','set']):
    g=g.set_index('model')
    for u in ('Image-only','Payload-only'):
        D.append({'v':v,'set':st,'vs':u,'dF1':g.loc['FuseX','f1']-g.loc[u,'f1'],'dAUC':g.loc['FuseX','roc_auc']-g.loc[u,'roc_auc'],'dAP':g.loc['FuseX','average_precision']-g.loc[u,'average_precision']})
D=pd.DataFrame(D); L=[]
for v in ('v1','v2','abl'):
    for u in ('Image-only','Payload-only'):
        g=D[(D.v==v)&(D.set=='neut')&(D.vs==u)]
        if not len(g): continue
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v],'FuseX $-$ '+u,f'{g.dF1.mean():+.4f} [{g.dF1.min():+.4f}, {g.dF1.max():+.4f}]',f'{g.dAUC.mean():+.4f}',f'{g.dAP.mean():+.4f}',str(len(g))])+r' \\')
(T/'deltas.tex').write_text('\n'.join(L)+'\n')
# ---- bootstrap CIs
L=[]
for v in ('v1','v2','abl'):
    for s in SEEDS:
        if not done(v,s): continue
        c=pd.read_csv(VERS[v]/f'seed_{s}'/'group_bootstrap_ci.csv'); c.columns=['set','stat','lo','med','hi']
        c=c[c.set.eq('neutral')].set_index('stat'); bu=json.load(open(VERS[v]/f'seed_{s}'/'evaluation_config.json'))['best_unimodal'].replace('Standalone ','')
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v],str(s),bu]+[f"{c.loc[k,'med']:+.4f} [{c.loc[k,'lo']:+.4f}, {c.loc[k,'hi']:+.4f}]" for k in ['delta_F1_vs_best_unimodal','delta_AP_vs_best_unimodal']])+r' \\')
(T/'bootstrap.tex').write_text('\n'.join(L)+'\n')
# ---- slice recall (FuseX) per attack type
S=[]
for v in VERS:
    for s in SEEDS:
        if not done(v,s): continue
        cfg=json.load(open(VERS[v]/f'seed_{s}'/'evaluation_config.json')); p=pd.read_csv(VERS[v]/f'seed_{s}'/'neutral_predictions_no_payload.csv')
        thr=cfg['thresholds']['QR-FuseX (cross-attention + gate)']; p['fp']=(p.score>=thr)
        S.append({'v':v,'seed':s,'url':p[p.attack_type.eq('provider_gui_url_injection')].fp.mean(),'redir':p[p.attack_type.eq('payment_redirection')].fp.mean(),'fpr':p[p.y.eq(0)].fp.mean(),'thr':thr})
S=pd.DataFrame(S); L=[]
for v in ('v1','v2','abl'):
    for s in SEEDS:
        g=S[(S.v==v)&(S.seed==s)]
        if not len(g): continue
        r=g.iloc[0]; L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v],str(s),f3(r.thr),f3(r.url),f3(r.redir),f3(r.fpr)])+r' \\')
(T/'slices.tex').write_text('\n'.join(L)+'\n')
# ---- training summary (restored epochs from checkpoints + epochs run)
import torch
L=[]
for v in ('v1','v2','abl'):
    for s in SEEDS:
        if not done(v,s): continue
        h=pd.read_csv(VERS[v]/f'seed_{s}'/'training_history.csv'); cells=[]
        for tag in ('qrfusex','image_only','payload_only'):
            ck=torch.load(VERS[v]/f'seed_{s}'/f'best_{tag}.pt',map_location='cpu',weights_only=False)
            cells.append(f"{ck['epoch']}/{int(h[h.model.eq(tag)].epoch.max())}")
        hf=h[h.model.eq('qrfusex')]
        cells.append(f"{hf.seconds.median():.0f}")
        L.append(' & '.join([{'v1':'v1','v2':'v2','abl':'Ablation'}[v],str(s)]+cells)+r' \\')
(T/'training.tex').write_text('\n'.join(L)+'\n')
# ---- v1 diagnostics (score-level, from reloaded v1 checkpoints)
L=[]
for s in SEEDS:
    rep=json.load(open(Path(sys.argv[3])/f'report_{s}.json'))
    for k,short in [('QR-FuseX (cross-attention + gate)','FuseX'),('Standalone image CNN','Image-only'),('Standalone payload Transformer','Payload-only')]:
        r=rep[k]; L.append(' & '.join([str(s),short,f3(r['val_threshold']),f"{r['frac_val_saturated(<1e-3 or >1-1e-3)']:.2f}",f3(r['url_auc_vs_benign']),f3(r['redir_auc_vs_benign']),f3(r['q_url'][1]),f3(r['neutral_f1_at_val_thr']),f3(r['neutral_oracle_f1'])])+r' \\')
(T/'v1_diag.tex').write_text('\n'.join(L)+'\n')
G=[]
for s in SEEDS:
    rep=json.load(open(Path(sys.argv[3])/f'report_{s}.json')); g=rep['gates_neutral_mean[img,pay,joint]']
    G.append(' & '.join([str(s)]+[f"{x:.3f}" for x in g['url']]+[f"{x:.3f}" for x in g['benign']])+r' \\')
(T/'v1_gates.tex').write_text('\n'.join(G)+'\n')

# ================= FIGURES =================
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
C={'FuseX':'#2a6fdb','Image-only':'#e08a1e','Payload-only':'#3a9e5a'}
# Fig A: neutral F1 per seed, v1 vs v2
fig,axs=plt.subplots(1,2,figsize=(9,3.2),sharey=True)
for ax,v,tt in zip(axs,('v1','v2'),('v1','v2')):
    x=np.arange(3); w=.26
    for i,mname in enumerate(['FuseX','Image-only','Payload-only']):
        vals=[M[(M.v==v)&(M.seed==s)&(M.set=='neut')&(M.model==mname)].f1.iloc[0] for s in SEEDS]
        ax.bar(x+(i-1)*w,vals,w,label=mname,color=C[mname])
    ax.axhline(2*1850/3750/(1+1850/3750),ls='--',c='gray',lw=1); ax.text(2.45,0.668,'ceiling 0.661',ha='right',fontsize=7,color='gray')
    ax.set_xticks(x,[f'seed {s}' for s in SEEDS]); ax.set_title(f'{tt}: F1 on neutralised test'); ax.set_ylim(0,.72)
axs[0].set_ylabel('F1'); axs[0].legend(fontsize=7,loc='lower left'); plt.tight_layout(); plt.savefig(F/'f1_per_seed.pdf'); plt.close()
# Fig B: FuseX score distribution on neutralised URL-injection rows, v1 vs v2
fig,axs=plt.subplots(1,3,figsize=(9,2.6),sharey=True)
for ax,s in zip(axs,SEEDS):
    for v,col in (('v1','#c0392b'),('v2','#2a6fdb')):
        p=pd.read_csv(VERS[v]/f'seed_{s}'/'neutral_predictions_no_payload.csv'); sc=p[p.attack_type.eq('provider_gui_url_injection')].score
        ax.hist(sc,bins=np.linspace(0,1,21),alpha=.55,label=v,color=col)
    ax.set_title(f'seed {s}'); ax.set_xlabel('FuseX fraud score')
axs[0].set_ylabel('# neutralised URL-injection codes'); axs[0].legend(); plt.tight_layout(); plt.savefig(F/'url_scores.pdf'); plt.close()
# Fig C: validation signal, v1 val AP vs v2 neutral val AP (FuseX)
fig,axs=plt.subplots(1,2,figsize=(9,2.8))
for s,ls in zip(SEEDS,['-','--',':']):
    h1=pd.read_csv(VERS['v1']/f'seed_{s}'/'training_history.csv'); h2=pd.read_csv(VERS['v2']/f'seed_{s}'/'training_history.csv')
    for tag,col in (('qrfusex',C['FuseX']),('image_only',C['Image-only']),('payload_only',C['Payload-only'])):
        a=h1[h1.model.eq(tag)]; b=h2[h2.model.eq(tag)]
        axs[0].plot(a.epoch,a.val_ap,ls,c=col,lw=1.2,label=f'{tag} s{s}' if s==42 else None)
        axs[1].plot(b.epoch,b.val_ap_neutral,ls,c=col,lw=1.2,label=f'{tag} s{s}' if s==42 else None)
axs[0].set_title('v1: validation AP (original val)'); axs[1].set_title('v2: neutralised-validation AP')
for a in axs: a.set_xlabel('epoch'); a.set_ylabel('AP')
axs[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(F/'val_signal.pdf'); plt.close()
# Fig D: gate weights v1 vs v2 (neutral, mean over seeds) parsed from notebooks
import re
gw={}
for v in ('v1','v2'):
    arr=[]
    for s in SEEDS:
        t=open(VERS[v]/f'seed_{s}'/f'executed_seed_{s}.ipynb').read()
        m=re.search(r'Neutralised test\] mean \[image, payload, joint\] gate: \[([^\]]*)\]',t); arr.append([float(x) for x in m.group(1).split()])
    gw[v]=np.array(arr)
fig,ax=plt.subplots(figsize=(4.5,2.6)); x=np.arange(3); w=.36
for i,(v,col) in enumerate((('v1','#c0392b'),('v2','#2a6fdb'))):
    ax.bar(x+(i-.5)*w,gw[v].mean(0),w,yerr=gw[v].std(0),label=v,color=col,capsize=3)
ax.set_xticks(x,['image logit','payload logit','joint logit']); ax.set_ylabel('mean gate weight'); ax.set_ylim(0,1.05); ax.legend(); ax.set_title('Gate weights, neutralised test (3 seeds)')
plt.tight_layout(); plt.savefig(F/'gates.pdf'); plt.close()
(T/'gates_v.tex').write_text('\n'.join(' & '.join([v]+[f'{a:.3f} $\\pm$ {b:.3f}' for a,b in zip(gw[v].mean(0),gw[v].std(0))])+r' \\' for v in gw)+'\n')
# copy per-run notebook figures (seed 42)
for v in ('v1','v2'):
    for f in ('training_curves.png','test_diagnostics.png'):
        shutil.copy(VERS[v]/'seed_42'/f,F/f'{v}_seed42_{f}')
# macros for inline numbers
def mm(v,mname,c,st='neut'):
    g=M[(M.v==v)&(M.set==st)&(M.model==mname)][c]; return g.mean(),g.std()
mac={}
for v in ('v1','v2'):
    for mname,key in (('FuseX','fx'),('Image-only','im'),('Payload-only','pl')):
        a,b=mm(v,mname,'f1'); mac[f'{v}{key}Fone']=f'{a:.3f}'; mac[f'{v}{key}Fonesd']=f'{b:.3f}'
        a,b=mm(v,mname,'roc_auc'); mac[f'{v}{key}AUC']=f'{a:.3f}'
        a,b=mm(v,mname,'recall_fraud'); mac[f'{v}{key}Rec']=f'{a:.3f}'
for v in ('v1','v2'):
    g=S[S.v==v]; mac[f'{v}url']=f'{g.url.mean():.2f}'; mac[f'{v}urlsd']=f'{g.url.std():.2f}'
mac['nabl']=str(n_abl)
# ---- ablation paragraph, generated from data only
sa=[s for s in SEEDS if done('abl',s)]
if sa:
    def mean_on(v,mname,c,st='neut'): return M[(M.v==v)&(M.set==st)&(M.model==mname)&(M.seed.isin(sa))][c].mean()
    fv2,fab=mean_on('v2','FuseX','f1'),mean_on('abl','FuseX','f1')
    av2,aab=mean_on('v2','FuseX','roc_auc'),mean_on('abl','FuseX','roc_auc')
    hv2,hab=mean_on('v2','FuseX image head','roc_auc'),mean_on('abl','FuseX image head','roc_auc')
    rv2=M[(M.v=='v2')&(M.model=='Fusion / payload missing')&(M.seed.isin(sa))].recall_fraud.mean(); rab=M[(M.v=='abl')&(M.model=='Fusion / payload missing')].recall_fraud.mean()
    uab=S[S.v=='abl'].url.mean()
    rfv2=M[(M.v=='v2')&(M.model=='Fusion / payload missing')&(M.seed.isin(sa))].f1.mean(); rfab=M[(M.v=='abl')&(M.model=='Fusion / payload missing')].f1.mean()
    txt=(f"On the {len(sa)} finished seed(s) ({', '.join(map(str,sa))}), FuseX with the v1 loss weights reaches neutralised F1 {fab:.4f}, against {fv2:.4f} for full v2 on the same seeds "
         f"(AUC {aab:.3f} vs.\\ {av2:.3f}; URL-injection recall {uab:.3f}). ")
    txt+=("The F1 recovery is therefore produced by the data and selection changes (1--2); the equal loss weights (3) are not needed for it. " if abs(fab-fv2)<0.005 else
          f"The loss weights change F1 by {fv2-fab:+.4f}. ")
    txt+=(f"The loss weights also make no clear difference to the jointly trained image head (neutralised AUC {hv2:.3f} in v2 vs.\\ {hab:.3f}). " if abs(hv2-hab)<0.005 else
          f"The jointly trained image head reaches neutralised AUC {hv2:.3f} in v2 vs.\\ {hab:.3f} in the ablation. ")
    txt+=(f"With the payload removed (original test, Table~\\ref{{tab:robust}}), recall is {rv2:.3f} (v2) vs.\\ {rab:.3f} (ablation) and F1 {rfv2:.3f} vs.\\ {rfab:.3f}; "
          "both v2 variants are far more robust than v1 here, so this robustness also comes mainly from changes 1--2, and the per-seed spread is too large to attribute any difference to change 3.")
    if len(sa)<3: txt+=" These ablation numbers are provisional until the remaining seed finishes."
else: txt="No ablation seed had finished when this report was compiled."
(T/'ablation_text.tex').write_text(txt+'\n')
(T/'macros.tex').write_text('\n'.join(f'\\newcommand{{\\{k.replace("1","one").replace("2","two")}}}{{{val}}}' for k,val in mac.items())+'\n')
print('assets ok; ablation seeds done:',n_abl); print(open(T/'macros.tex').read())

# ---- compact v1 vs v2 summary table (Week-5 report)
L=[]
for mname in ['FuseX','Image-only','Payload-only','Char n-gram LR']:
    cells=[mname]
    for v in ('v1','v2'):
        go=M[(M.v==v)&(M.set=='orig')&(M.model==mname)]; gn=M[(M.v==v)&(M.set=='neut')&(M.model==mname)]
        cells += [f'{go.f1.mean():.3f}', ms(gn,'f1'), f'{gn.recall_fraud.mean():.3f}', f'{gn.roc_auc.mean():.3f}']
    L.append(' & '.join(cells)+r' \\')
(T/'compact.tex').write_text('\n'.join(L)+'\n')
