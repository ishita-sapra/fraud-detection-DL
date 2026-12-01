"""Builds URL_RNN_Transformer_Experiments.ipynb. Usage: python build_url_notebook.py <out.ipynb>"""
import sys, nbformat as nbf
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# URL-only models: baseline RNN, pretrained-transformer embeddings, and RNN improvements
Requested at the last review:
1. Build a **baseline RNN** for the URLs alone, **tokenised on `/` and `?`**.
2. In parallel, use a **pretrained transformer** and check whether its **embeddings alone** do better.
3. **Improve the RNN** step by step, recording all performance metrics.

**Data.** Kaggle *benign-and-malicious-urls* (632k URLs), cleaned by the team's existing repo pipeline (`src/qrfraud/data.py::build_kaggle_clean`; run by `data_pipeline/run_url_pipeline.py`):
- scheme and `www.` stripped;
- printable URLs of 4–200 characters kept;
- URLs that appear under both labels dropped, duplicates removed;
- 20,000 URLs per class sampled, split 70/15/15 with seed 0.

This is the same sample and split as iteration 1, so the results compare directly with the iteration-1 URL models.

**Protocol (every model).**
- Train on the train split; choose the checkpoint and the decision threshold (max F1) on validation; report on the test split once.
- 3 seeds (0, 1, 2), reported as mean ± s.d.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion counts, parameters and training time.
""")
code(r"""
import sys, os, json, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'url_models'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import urlrnn as U
warnings.filterwarnings('ignore')
SEEDS = [int(x) for x in os.environ.get('URL_SEEDS', '0,1,2').split(',')]
EPOCHS = int(os.environ.get('URL_EPOCHS', 15))
U.OUT.mkdir(parents=True, exist_ok=True)
print('Device:', U.DEVICE, '| torch', torch.__version__, '| results ->', U.OUT)
data = U.load_data()
for s, d in data.items():
    print(f'{s:5s}: {len(d):6d} URLs | malicious {d.label.mean():.3f} | mean length {d.url.str.len().mean():.1f} chars')
""")

md(r"""
## 1. Tokenisation
**Baseline (as requested):** split every URL on `/` and `?`, keeping both characters as tokens. Vocabulary from the train split (tokens seen at least twice); everything else becomes `<unk>`.
""")
code(r"""
ex = data['train'].sample(6, random_state=3).url.tolist()
for u in ex:
    print(u, '\n   slash/?:', U.tok_slash_q(u), '\n   fine    :', U.tok_fine(u))
""")

RESULTS = r"""
ALL, HIST, PROBS = [], {}, {}
def run(cfg):
    cfg.epochs = EPOCHS
    for s in SEEDS:
        r, h, p = U.train_rnn(cfg, s, data)
        U.save_run(r, h, p, cfg); ALL.append(r); HIST[(cfg.name, s)] = h; PROBS[(cfg.name, s)] = p
    df = pd.DataFrame([r for r in ALL if r['model'] == cfg.name])
    cols = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    summ = df[cols].agg(['mean', 'std']).T.round(4)
    print(f"\n{cfg.name}: params {df.params.iloc[0]:,} | vocab {df.vocab.iloc[0]:,} | test OOV {df.oov_rate_test.iloc[0]:.1%} "
          f"| best epoch {df.best_epoch.tolist()} | {df.sec_per_epoch.mean():.1f}s/epoch")
    display(summ.T)
    return df
"""

md(r"""
## 2. Baseline RNN (R0)
`/ ?` tokens → embedding (128) → 1-layer unidirectional LSTM (128) → last hidden state → linear → sigmoid.
- **Training:** AdamW, lr 1e-3, batch 128, up to 15 epochs, early stopping on validation AUC (patience 3).
- **Loss and regularisation:** BCE loss, gradient clipping at 1.0, no dropout.
""")
code(RESULTS + r"""
R0 = U.Config('R0_baseline_LSTM', tokeniser='slash_q', note='/ ? tokens, uni-LSTM, last state')
run(R0);
""")

md(r"""
## 3. Pretrained transformer: frozen embeddings + light classifier
Each URL goes through a pretrained transformer with its own tokenizer, with **no fine-tuning**. The last hidden layer is mean-pooled over real tokens, and only a classifier is trained on top:
- logistic regression, with C chosen on validation;
- a 1-hidden-layer MLP (256 units, early stopping).

Two encoders:
- **DistilBERT-base-uncased**: general English, WordPiece.
- **CodeBERT-base**: trained on code and natural language, byte-level BPE, so no unknown tokens.

The encoder is deterministic, so seeds only affect the MLP.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
TRANSFORMERS = {'DistilBERT': 'distilbert-base-uncased', 'CodeBERT': 'microsoft/codebert-base'}
EMB = {}
for short, name in TRANSFORMERS.items():
    t0 = time.time(); embs = {}
    for s in ('train', 'val', 'test'):
        embs[s], info = U.transformer_embeddings(name, data[s].url.tolist())
    EMB[short] = (embs, info, time.time() - t0)
    print(f'{short}: {info["encoder_params"]:,} frozen parameters | unknown-token rate {info["unk_rate"]:.2%} | embedding time {time.time()-t0:.0f}s | dim {embs["train"].shape[1]}')
yv, yt, ytr = (data[s].label.to_numpy() for s in ('val', 'test', 'train'))
for short, (embs, info, sec) in EMB.items():
    sc = StandardScaler().fit(embs['train']); Z = {s: sc.transform(v) for s, v in embs.items()}
    best = max(((C, U.roc_auc_score(yv, LogisticRegression(C=C, max_iter=3000).fit(Z['train'], ytr).predict_proba(Z['val'])[:, 1]))
                for C in (0.01, 0.1, 1.0)), key=lambda t: t[1])[0]
    for seed in SEEDS:
        for clf_name, clf in (('LogReg', LogisticRegression(C=best, max_iter=3000, random_state=seed)),
                              ('MLP', MLPClassifier((256,), early_stopping=True, random_state=seed, max_iter=200))):
            if clf_name == 'LogReg' and seed != SEEDS[0]:
                r = dict(next(x for x in ALL if x['model'] == f'{short}+LogReg' and x['seed'] == SEEDS[0])); r['seed'] = seed; ALL.append(r); continue
            clf.fit(Z['train'], ytr)
            pv, pt = clf.predict_proba(Z['val'])[:, 1], clf.predict_proba(Z['test'])[:, 1]
            r = {'model': f'{short}+{clf_name}', 'seed': seed, **U.metrics(yt, pt, U.best_threshold(yv, pv)),
                 'params': int(sum(np.prod(w.shape) for w in (clf.coefs_ + clf.intercepts_)) if clf_name == 'MLP' else clf.coef_.size + 1),
                 'frozen_params': info['encoder_params'], 'unk_rate': info['unk_rate'], 'embed_sec': sec}
            ALL.append(r); PROBS[(r['model'], seed)] = pt
    for clf_name in ('LogReg', 'MLP'):
        df = pd.DataFrame([x for x in ALL if x['model'] == f'{short}+{clf_name}'])
        print(f'\n{short}+{clf_name} (C={best} for LogReg)'); display(df[['accuracy','precision','recall','f1','roc_auc','pr_auc']].agg(['mean','std']).round(4))
""")

md(r"""
## 4. Improving the RNN, one change at a time
Each step keeps everything from the previous step, changes one thing, and is run on the same 3 seeds:

| Step | Change | Motivation |
|---|---|---|
| R1 | bidirectional LSTM + mean & max pooling over all time steps | the last state of a one-directional RNN sees the start of a short URL only through a long chain; pooling over every position uses the whole URL |
| R2 | finer tokenisation: also split on `. - _ = & : ; , % + # ~ @` (keep `/` and `?`) | with only `/` and `?`, whole domains are single tokens and about 32% of test tokens are unseen in training |
| R3 | character-CNN embedding for every token (kernels 2/3/4), concatenated with the word embedding | unseen tokens (new domains, IDs) still get a representation from their characters |
| R4 | attention pooling + dropout 0.3 + embedding dropout 0.1 + weight decay 1e-4 | the bigger model overfits after a few epochs (validation loss rises); learned pooling + regularisation |

As a side check we also train **C1**, a plain character-level BiLSTM (each character is a token), to compare with the token-based models.
""")
code(r"""
R1 = U.Config('R1_BiLSTM_meanmax', tokeniser='slash_q', bidirectional=True, pooling='meanmax', note='R0 + BiLSTM + mean/max pooling')
run(R1);
""")
code(r"""
R2 = U.Config('R2_fine_tokens', tokeniser='fine', bidirectional=True, pooling='meanmax', max_tokens=96, note='R1 + split on . - _ = & etc.')
run(R2);
""")
code(r"""
R3 = U.Config('R3_char_CNN', tokeniser='fine', bidirectional=True, pooling='meanmax', max_tokens=96, char_cnn=True, note='R2 + char-CNN per token')
run(R3);
""")
code(r"""
R4 = U.Config('R4_attn_regularised', tokeniser='fine', bidirectional=True, pooling='attn', max_tokens=96, char_cnn=True,
              dropout=0.3, emb_dropout=0.1, weight_decay=1e-4, note='R3 + attention pooling + dropout + weight decay')
run(R4);
""")
code(r"""
C1 = U.Config('C1_char_BiLSTM', tokeniser='char', bidirectional=True, pooling='meanmax', max_tokens=200, emb=32, min_freq=1,
              note='character-level BiLSTM (reference)')
run(C1);
""")

md(r"""
## 5. Reference: character n-gram TF-IDF + logistic regression (iteration-1 shortcut baseline)
""")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=300_000)
Xtr = vec.fit_transform(data['train'].url)
lr = LogisticRegression(max_iter=3000, C=10.0).fit(Xtr, ytr)
pv, pt = lr.predict_proba(vec.transform(data['val'].url))[:, 1], lr.predict_proba(vec.transform(data['test'].url))[:, 1]
r = {'model': 'Char n-gram LR', **U.metrics(yt, pt, U.best_threshold(yv, pv)), 'params': lr.coef_.size + 1}
for s in SEEDS: ALL.append({**r, 'seed': s})
PROBS[('Char n-gram LR', 0)] = pt
display(pd.DataFrame([r])[['accuracy','precision','recall','f1','roc_auc','pr_auc']].round(4))
""")

md("## 6. Summary of all models (test split, mean ± s.d. over 3 seeds)")
code(r"""
res = pd.DataFrame(ALL); res.to_csv(U.OUT / 'all_runs.csv', index=False)
order = ['R0_baseline_LSTM','R1_BiLSTM_meanmax','R2_fine_tokens','R3_char_CNN','R4_attn_regularised','C1_char_BiLSTM',
         'DistilBERT+LogReg','DistilBERT+MLP','CodeBERT+LogReg','CodeBERT+MLP','Char n-gram LR']
cols = ['accuracy','precision','recall','f1','roc_auc','pr_auc']
g = res.groupby('model')
summary = pd.concat([g[cols].mean().add_suffix('_mean'), g[cols].std().add_suffix('_std'),
                     g[['params']].first(), g[['oov_rate_test','sec_per_epoch','best_epoch']].mean() if 'oov_rate_test' in res else None], axis=1).reindex(order)
summary.to_csv(U.OUT / 'summary.csv')
show = pd.DataFrame({c: summary[f'{c}_mean'].map('{:.4f}'.format) + ' ± ' + summary[f'{c}_std'].fillna(0).map('{:.4f}'.format) for c in cols})
show['params'] = summary.params.map(lambda v: f'{int(v):,}')
display(show)
""")
code(r"""
fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
m = summary.dropna(subset=['f1_mean'])
for ax, c in zip(axs[:2], ('f1', 'roc_auc')):
    ax.barh(m.index[::-1], m[f'{c}_mean'][::-1], xerr=m[f'{c}_std'][::-1].fillna(0), color=['#888' if 'BERT' in i or 'n-gram' in i else '#2a6fdb' for i in m.index[::-1]])
    ax.set_xlim(m[f'{c}_mean'].min() - 0.03, 1); ax.set_title(f'Test {c.upper().replace("_"," ")} (mean ± s.d., 3 seeds)')
for name in ['R0_baseline_LSTM','R1_BiLSTM_meanmax','R2_fine_tokens','R3_char_CNN','R4_attn_regularised']:
    h = pd.DataFrame(HIST[(name, 0)]); axs[2].plot(h.epoch, h.val_loss, label=name)
axs[2].set_title('Validation loss per epoch (seed 0)'); axs[2].set_xlabel('epoch'); axs[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(U.OUT / 'url_models_summary.png', dpi=150); plt.show()

from sklearn.metrics import roc_curve
plt.figure(figsize=(6, 5))
for name in ['R0_baseline_LSTM','R4_attn_regularised','C1_char_BiLSTM','DistilBERT+MLP','CodeBERT+MLP','Char n-gram LR']:
    fpr, tpr, _ = roc_curve(yt, PROBS[(name, 0)]); plt.plot(fpr, tpr, label=f'{name} ({U.roc_auc_score(yt, PROBS[(name,0)]):.3f})')
plt.plot([0,1],[0,1],':',c='gray'); plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend(fontsize=7); plt.title('Test ROC (seed 0)')
plt.tight_layout(); plt.savefig(U.OUT / 'url_models_roc.png', dpi=150); plt.show()
""")
code(r"""
# training curves of every RNN (seed 0)
names = ['R0_baseline_LSTM','R1_BiLSTM_meanmax','R2_fine_tokens','R3_char_CNN','R4_attn_regularised','C1_char_BiLSTM']
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for n in names:
    h = pd.DataFrame(HIST[(n, 0)]); axs[0].plot(h.epoch, h.train_loss, '--', label=f'{n} train'); axs[0].plot(h.epoch, h.val_loss, label=f'{n} val')
    axs[1].plot(h.epoch, h.val_auc, label=n)
axs[0].set_title('Loss (seed 0)'); axs[1].set_title('Validation ROC-AUC (seed 0)')
for a in axs: a.set_xlabel('epoch'); a.legend(fontsize=6)
plt.tight_layout(); plt.savefig(U.OUT / 'url_rnn_training_curves.png', dpi=150); plt.show()

# errors of the best RNN (seed 0): most confident mistakes
best_rnn = summary.loc[names].f1_mean.idxmax(); p = PROBS[(best_rnn, 0)]
thr = res[(res.model == best_rnn) & (res.seed == 0)].threshold.iloc[0]
err = data['test'].assign(score=p, pred=(p >= thr).astype(int)); err = err[err.pred != err.label]
print('Best RNN by F1:', best_rnn, '| errors (seed 0):', len(err), '| FP', int((err.label == 0).sum()), 'FN', int((err.label == 1).sum()))
display(err.assign(conf=(err.score - 0.5).abs()).sort_values('conf', ascending=False).head(12)[['url', 'label', 'score']])
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "QR-FuseX (.venv)", "language": "python", "name": "qrfusex"}, "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(cells), "cells")
