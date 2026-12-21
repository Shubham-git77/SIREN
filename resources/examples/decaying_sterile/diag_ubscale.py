"""How much larger must the MicroBooNE nu_e appearance be to reach HKZ's Table I MicroBooNE dchi2?
Scales the appeared (osc + decay) nu_e component only; disappearance and backgrounds unchanged.
Also prints the Asimov (null-expectation) dchi2 at the same points."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, hkz, ub_fit
from hkz import Params
ub = hkz.MicroBooNE()
pts = {"3+1 .18 (24)": Params("osc", 0.18, 0.031, 0.42), "I g3 (24)": Params("I", 19, 0.020, 0.011, 3.0), "I g2.5 (22)": Params("I", 29, 0.021, 0.0098, 2.5),
       "I g1 (23)": Params("I", 240, 0.013, 0.012, 1.0), "II Ue0 (20)": Params("II", 2.7e6, 0, 0.012, 1e-3), "II Ue.1 (21)": Params("II", 8.9e6, 0.1, 0.0045, 1e-3)}
n0 = ub.chi2_null()
orig = ub.ratios
for k, p in pts.items():
    row = []
    for f in (1.0, 1.5, 2.0, 2.5, 3.0):
        def rat(pp, f=f):
            e, mu = orig(pp); e = dict(e); e["osc_app"] = e["osc_app"] * f; e["dec_app"] = e["dec_app"] * f; return e, mu
        ub.ratios = rat
        row.append(round(ub.chi2(p) - n0, 1))
    ub.ratios = orig
    print(f"{k:14s} app x1, 1.5, 2, 2.5, 3 -> {row}   Asimov x1 {ub.chi2(p, asimov=True):.1f}")
