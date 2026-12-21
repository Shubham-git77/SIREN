"""MiniBooNE fit diagnostics: best decay-model and 3+1 dchi2 under variants V=base|nonumu|app2x (env)."""
import sys,os; sys.path.insert(0,'.'); import numpy as np, hkz
from hkz import Params
variant=os.environ.get('V','base')
mb=hkz.MiniBooNE(combined=os.environ.get('COMB','1')=='1')
if variant=='nonumu':
    for md in mb.modes:
        old=md.pieces
        def f(p,split=False,old=old,md=md):
            r=old(p,split)
            if split: return r
            return r[0],r[1],md.m.numu,r[3]
        md.pieces=f
if variant=='app2x':   # double the decay appearance in the lowest two bins
    for md in mb.modes:
        old=md.pieces
        def f(p,split=False,old=old,md=md):
            s=old(p,True); a=s['app_dec'].copy(); a[:2]*=1.8
            r=old(p,False); return r[0]-s['app_dec']+a,r[1],r[2],r[3]
        md.pieces=f
n=mb.chi2_null()
for model,g,dm,ues in [('II',1e-3,2.7e6,[0.0]),('I',2.5,29,[0.005,0.01,0.02,0.04])]:
    best=(1e9,)
    for ue in ues:
      for um in np.logspace(-3.5,-1,21):
        c=mb.chi2(Params(model,dm,ue,um,g))-n
        if c<best[0]: best=(c,ue,um)
    print(variant,model,dm,'best %.2f Ue %.3g Um %.3g'%best)
best=(1e9,)
for dm in np.logspace(-1.3,1,16):
  for ue in np.logspace(-3,-0.3,10):
    for um in np.logspace(-2,-0.3,10):
      if ue+um<1:
        c=mb.chi2(Params('osc',dm,ue,um))-n
        if c<best[0]: best=(c,dm,ue,um)
print(variant,'3+1 best %.2f dm %.3g Ue %.3g Um %.3g'%best)
