# Reload a finished run's checkpoints (no retraining) and dump score-level diagnostics.
import json,sys,os
import matplotlib; matplotlib.use('Agg')
nb=json.load(open(sys.argv[1])); outjson=sys.argv[2]
G={'display':lambda *a,**k: None}
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
import builtins
for i,s in enumerate(code):
    if 'hist_fusion=fit(' in s:
        exec(s.split('MODELS={}')[0],G)   # defines run_epoch/fit only
        exec('''
MODELS={}
for name,cls,tag in [('QR-FuseX',lambda:QRFuseX(),'qrfusex'),('Standalone image CNN',lambda:UniModal('image'),'image_only'),('Standalone payload Transformer',lambda:UniModal('payload'),'payload_only')]:
    m=cls().to(DEVICE); m.load_state_dict(torch.load(OUT/f'best_{tag}.pt',map_location=DEVICE,weights_only=False)['state_dict']); m.eval(); MODELS[name]=m
''',G); continue
    if s.startswith('def metrics('): break
    if s.startswith('import importlib.util'): continue
    exec(s,G)
    if 'SEED=int(' in s: G['OUT']=G['Path'](os.environ['DIAG_OUT'])
exec(open(os.path.join(os.path.dirname(__file__),'diag_body.py')).read(),G)
json.dump(G['REPORT'],open(outjson,'w'),indent=1,default=float)
