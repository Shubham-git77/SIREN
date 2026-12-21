"""Hypothesis test for the MiniBooNE lowest-bin gap: daughters below the fullosc ntuple's lowest true
energy clipped into the lowest populated true-E row (as an underflow), with/without the GENIE sigma ratio.
Reports the decay appearance per MeV at the Fig. 2 point (paper: ~0.9, 0.8, 0.9, 0.8 ev/MeV in bins 1-4)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, hkz, mb_fit
from hkz import Params
mb = hkz.MiniBooNE(); m = mb.modes[0]; s = m.m.siren
p = Params("I", 1e6, 0.05, 0.003, 1.0)
fl = m.eng.fluxes(p, parts=True)
dec = fl[12]["dec_app"] + fl[-12]["dec_app"]
w = np.diff(mb_fit.E_EDGES) * 1e3
rows = np.flatnonzero(m.FO.sum(1) > 0); r0 = rows[0]
Ec = 0.5 * (s.E[1:] + s.E[:-1])
r = np.where(m.phimu0 > 0, dec / np.maximum(m.phimu0, 1e-300), 0)
base = r @ m.FO
# sigma_nue_CCQE-like proxy from SIREN response: total nue response per unit flux
sig = sum(s.Re[f].sum(1) for f in (12,))           # response summed over E_vis bins (has eff); fallback below
z = np.load(os.environ["RESP"]); 
print("lowest populated true row", r0, "E =", s.E[r0], "-", s.E[r0 + 1])
below = dec[:r0]
for lab, wsig in (("clip, no sigma correction", np.ones(r0)), ):
    extra = (below * wsig).sum() / m.phimu0[r0] * m.FO[r0]
    print(lab, "decay app ev/MeV:", np.round((base + extra) / w, 2)[:6], " (default", np.round(base / w, 2)[:6], ")")
# clip into the lowest-populated true bin of a COARSE migration matrix (MB E_QE-like true bins of 0.1 GeV)
cb = np.arange(0, 3.01, 0.1); k = np.clip(np.digitize(Ec, cb) - 1, 0, len(cb) - 2)
FOc = np.zeros((len(cb) - 1, 11)); np.add.at(FOc, k, m.FO)
phic = np.bincount(k, m.phimu0, len(cb) - 1); decc = np.bincount(k, dec, len(cb) - 1)
firstc = np.flatnonzero(FOc.sum(1) > 0)[0]
decc2 = decc.copy(); decc2[firstc] += decc[:firstc].sum(); decc2[:firstc] = 0
rc = np.where(phic > 0, decc2 / np.maximum(phic, 1e-300), 0)
print("coarse 0.1-GeV true bins, underflow clipped:", np.round((rc @ FOc) / w, 2)[:6])
# variant: underflow (< 0.2 GeV) daughters put into the 0.2-0.3 GeV true bin (paper-style binning starting at 0.2)
cb2 = np.r_[0.0, np.arange(0.2, 3.01, 0.1)]; k2 = np.clip(np.digitize(Ec, cb2) - 1, 0, len(cb2) - 2)
FO2 = np.zeros((len(cb2) - 1, 11)); np.add.at(FO2, k2, m.FO)
phi2 = np.bincount(k2, m.phimu0, len(cb2) - 1); dec2 = np.bincount(k2, dec, len(cb2) - 1)
FO2[1] += FO2[0]; phi2[1] += 0; dec2[1] += dec2[0]; FO2[0] = 0; dec2[0] = 0
r2 = np.where(phi2 > 0, dec2 / np.maximum(phi2, 1e-300), 0)
print("underflow -> 0.2-0.3 GeV true bin:", np.round((r2 @ FO2) / w, 2)[:6])
